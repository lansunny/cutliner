import { Clapperboard, Crosshair, Layers3, ListChecks, Minus, Pause, Play, Scissors, SkipBack, Trash2, ZoomIn, ZoomOut } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { DragEvent, PointerEvent, ReactNode } from 'react';
import { allowStoryboardDrop, MAX_ASSEMBLY_SECONDS, readStoryboardDrop } from './storyboard-state';
import type { StoryboardDrag } from './storyboard-state';
import { endAt, frameTime, freezeTimeline, MAX_VIDEO_CLIPS, MAX_VIDEO_TRACKS, MIN_CLIP } from './video-timeline-state';
import type { EditTimeline, ShotTimelineEdit, VisibleClip } from './video-timeline-state';
import { formatTimecode as clock } from './editor-state';
import ContextMenu, { menuAnchor, opensMenu } from './AssetMenu';
import type { MenuAnchor } from './AssetMenu';

type Props = {
  clips: VisibleClip[]; tracks: number; duration: number; cursor: number; selectedIds: string[]; previewDuration: number;
  playing: boolean; editable: boolean; limit: number;
  zoomCommand?: { seq: number; value: number };
  onPlay: () => void; onSeek: (time: number) => void; onSelect: (clip: VisibleClip, additive?: boolean) => void;
  onFineTune: (clip: VisibleClip) => void;
  onChange: (next: EditTimeline, shotEdit?: ShotTimelineEdit, split?: { parent: string; child: string }) => void;
  onDrop: (payload: StoryboardDrag, track: number, at: number) => void;
  sourceDuration: (id: string) => number;
};

type Move = { pointer: number; mode: 'clip' | 'start' | 'end'; x: number; y: number; original: VisibleClip;
  next: VisibleClip; moved: boolean };
const bounded = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

function Tool({ label, icon, disabled, pressed, danger, onClick }: { label: string; icon: ReactNode; disabled?: boolean; pressed?: boolean; danger?: boolean; onClick: () => void }) {
  return <button type="button" className={`timeline-action cl-control cl-icon${danger ? ' cl-danger' : ''}`} aria-label={label} title={label} aria-pressed={pressed} disabled={disabled} onClick={onClick}>{icon}</button>;
}

export default function VideoTimeline({ clips, tracks, duration, cursor, selectedIds, previewDuration, playing, editable, limit, zoomCommand,
  onPlay, onSeek, onSelect, onFineTune, onChange, onDrop, sourceDuration }: Props) {
  const scroll = useRef<HTMLDivElement>(null);
  const lane = useRef<HTMLDivElement>(null);
  const gesture = useRef<Move | null>(null);
  const dragFrame = useRef(0);
  const rulerPointer = useRef<number | null>(null);
  const [width, setWidth] = useState(420);
  const [zoom, setZoom] = useState(1);
  useEffect(() => { if (zoomCommand) setZoom(zoomCommand.value); }, [zoomCommand]);
  const [moving, setMoving] = useState<VisibleClip>();
  const [menu, setMenu] = useState<(MenuAnchor & { clipId: string })>();
  const [multi, setMulti] = useState(false);
  const selected = selectedIds.length === 1 ? clips.find(clip => clip.id === selectedIds[0]) : undefined;
  const menuClip = menu && clips.find(clip => clip.id === menu.clipId);
  const scale = bounded((width - 48) / Math.max(duration + 2, 12), .5, 46) * zoom;
  const trackWidth = Math.max(width - 32, (Math.max(duration, moving ? endAt(moving) : 0) + 3) * scale);
  const timeAt = (x: number, box: HTMLElement) => Math.max(0, (x - box.getBoundingClientRect().left) / scale);
  const step = [.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find(value => value * scale >= 54) ?? 1200;
  const ticks = Array.from({ length: Math.floor(trackWidth / (step * scale)) + 1 }, (_, i) => i * step);

  useEffect(() => {
    const node = scroll.current;
    if (!node) return;
    const observer = new ResizeObserver(() => setWidth(node.clientWidth));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  useEffect(() => () => cancelAnimationFrame(dragFrame.current), []);

  function snap(value: number, movingId?: string, length = 0) {
    const distance = 7 / scale;
    const edges = [0, ...clips.filter(clip => clip.id !== movingId).flatMap(clip => [clip.at, endAt(clip)])];
    let closest = distance, result = frameTime(value);
    for (const edge of edges) for (const shift of [0, length]) {
      const candidate = edge - shift;
      if (candidate >= 0 && Math.abs(value - candidate) < closest) {
        closest = Math.abs(value - candidate); result = candidate;
      }
    }
    return result;
  }

  function commit(next: VisibleClip, original: VisibleClip) {
    if (!editable || original.locked || (next.at === original.at && next.track === original.track &&
        next.start === original.start && next.end === original.end)) return;
    const edit: ShotTimelineEdit | undefined = next.shot_id && (next.start !== original.start || next.end !== original.end)
      ? { id: next.shot_id, range: [next.start, next.end] } : undefined;
    onChange(freezeTimeline(tracks, clips.map(clip => clip.id === next.id ? next : clip)), edit);
  }

  const editBlocked = (clip: VisibleClip) => !editable ? '剪辑项目暂不可编辑' : clip.locked ? '请先解锁镜头' : undefined;
  const splitBlocked = (clip: VisibleClip) => editBlocked(clip) ||
    (clips.length >= MAX_VIDEO_CLIPS ? '序列片段已达上限' : cursor - clip.at < MIN_CLIP || endAt(clip) - cursor < MIN_CLIP
      ? '先把播放头移到片段内部' : undefined);

  function remove(clip = selected) {
    if (!clip || editBlocked(clip)) return;
    onChange(freezeTimeline(tracks, clips.filter(item => item.id !== clip.id)), clip.shot_id ? { id: clip.shot_id } : undefined);
  }

  function split(clip = selected) {
    if (!clip || splitBlocked(clip)) return;
    const middle = clip.start + frameTime(cursor - clip.at);
    if (middle - clip.start < MIN_CLIP || clip.end - middle < MIN_CLIP) return;
    const left = { ...clip, end: middle };
    const right = { ...clip, id: crypto.randomUUID(), shot_id: undefined, start: middle, at: endAt(left) };
    onChange(freezeTimeline(tracks, clips.flatMap(item => item.id === clip.id ? [left, right] : [item])),
      clip.shot_id ? { id: clip.shot_id, range: [clip.start, middle] } : undefined, { parent: clip.id, child: right.id });
  }

  function start(event: PointerEvent<HTMLButtonElement>, clip: VisibleClip, mode: Move['mode']) {
    if (event.button !== 0) return;
    event.stopPropagation();
    if (mode === 'clip' && (multi || event.ctrlKey || event.metaKey || event.shiftKey)) { onSelect(clip, true); return; }
    if (mode === 'clip') onSelect(clip);
    else onFineTune(clip);
    if (!editable || clip.locked) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    gesture.current = { pointer: event.pointerId, mode, original: clip, x: event.clientX, y: event.clientY, next: clip, moved: false };
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    const active = gesture.current;
    if (!active || event.pointerId !== active.pointer) return;
    if (!active.moved && Math.hypot(event.clientX - active.x, event.clientY - active.y) < 3) return;
    active.moved = true;
    const { original, mode } = active, delta = (event.clientX - active.x) / scale;
    const maxTime = Math.min(limit, MAX_ASSEMBLY_SECONDS);
    if (mode === 'clip') {
      const pointed = [...(lane.current?.querySelectorAll<HTMLElement>('[data-video-track]') ?? [])].find(row => {
        const box = row.getBoundingClientRect(); return event.clientY >= box.top && event.clientY <= box.bottom;
      });
      const length = original.end - original.start;
      active.next = { ...original, track: pointed ? Number(pointed.dataset.videoTrack) : active.next.track,
        at: bounded(snap(original.at + delta, original.id, length), 0, maxTime - length) };
    } else if (mode === 'start') {
      const start = bounded(original.start + frameTime(delta), Math.max(0, original.start - original.at), original.end - MIN_CLIP);
      active.next = { ...original, start, at: Math.max(0, original.at + start - original.start) };
    } else {
      const end = bounded(original.end + frameTime(delta), original.start + MIN_CLIP,
        Math.min(sourceDuration(original.media_id) || original.end, original.start + maxTime - original.at));
      active.next = { ...original, end };
    }
    if (!dragFrame.current) dragFrame.current = requestAnimationFrame(() => {
      dragFrame.current = 0;
      if (gesture.current === active) setMoving(active.next);
    });
  }

  function finish(event: PointerEvent<HTMLDivElement>, save: boolean) {
    const active = gesture.current;
    if (!active || event.pointerId !== active.pointer) return;
    gesture.current = null;
    cancelAnimationFrame(dragFrame.current);
    dragFrame.current = 0;
    setMoving(undefined);
    if (save && active.moved) commit(active.next, active.original);
  }

  function drop(event: DragEvent<HTMLDivElement>, track: number) {
    if (!editable) return;
    const payload = readStoryboardDrop(event);
    if (payload) onDrop(payload, track, bounded(snap(timeAt(event.clientX, event.currentTarget)), 0, limit));
  }

  return <section className="video-timeline" aria-label="成片顺序"
    onKeyDown={event => {
      if (event.key === 'Delete' && selected) { event.preventDefault(); remove(); }
    }}>
    <header className="dock-heading video-timeline-heading"><Clapperboard size={15}/><h2>序列</h2>
      <small>{selectedIds.length ? `已选 ${selectedIds.length} 段 · ${clock(previewDuration, true)}` : `${clock(cursor, true)} / ${clock(duration, true)}`}</small>
      <div className="timeline-actions" aria-label="时间线工具" role="group">
        <div className="cl-tool-group" role="group" aria-label="播放和选择">
        <Tool label={playing ? '暂停序列' : '播放序列'} pressed={playing} icon={playing ? <Pause size={14}/> : <Play size={14}/>} disabled={!duration} onClick={onPlay}/>
        <Tool label="多选片段" icon={<ListChecks size={14}/>} pressed={multi} onClick={() => setMulti(value => !value)}/>
        <Tool label="原片精调" icon={<Crosshair size={14}/>} disabled={!selected} onClick={() => selected && onFineTune(selected)}/>
        </div><div className="cl-tool-group" role="group" aria-label="轨道和剪切">
        <Tool label="新增视频轨" icon={<Layers3 size={14}/>} disabled={!editable || tracks >= MAX_VIDEO_TRACKS} onClick={() => onChange(freezeTimeline(tracks + 1, clips))}/>
        <Tool danger label="移除空轨" icon={<Minus size={14}/>} disabled={!editable || tracks <= 1 || clips.some(clip => clip.track === tracks - 1)}
          onClick={() => onChange(freezeTimeline(tracks - 1, clips))}/>
        <Tool label="在播放头处分割" icon={<Scissors size={14}/>} disabled={!selected || !!splitBlocked(selected)} onClick={() => split()}/>
        <Tool danger label="移除选中片段" icon={<Trash2 size={14}/>} disabled={!selected || !!editBlocked(selected)} onClick={() => remove()}/>
        </div><div className="cl-tool-group" role="group" aria-label="时间线缩放">
        <Tool label="缩小时间线" icon={<ZoomOut size={14}/>} disabled={zoom <= .5} onClick={() => setZoom(value => Math.max(.5, value / 1.35))}/>
        <Tool label="放大时间线" icon={<ZoomIn size={14}/>} disabled={zoom >= 8} onClick={() => setZoom(value => Math.min(8, value * 1.35))}/>
        </div>
      </div>
    </header>
    <div ref={scroll} className="video-timeline-scroll">
      <div ref={lane} className="video-timeline-grid" style={{ width: trackWidth + 32, '--seconds-step': `${step * scale}px` } as React.CSSProperties}
        onPointerMove={move} onPointerUp={event => finish(event, true)} onPointerCancel={event => finish(event, false)}
        onLostPointerCapture={event => finish(event, false)}>
        <div className="video-timeline-ruler">
          <span className="video-track-label">↕</span>
          <div className="video-timeline-ruler-body" aria-label="拖动序列播放头"
            onPointerDown={event => {
              if (event.button !== 0 || !duration) return;
              event.currentTarget.setPointerCapture(event.pointerId);
              rulerPointer.current = event.pointerId;
              onSeek(Math.min(duration, frameTime(timeAt(event.clientX, event.currentTarget))));
            }} onPointerMove={event => {
              if (rulerPointer.current === event.pointerId) onSeek(Math.min(duration, frameTime(timeAt(event.clientX, event.currentTarget))));
            }} onLostPointerCapture={() => { rulerPointer.current = null; }}>
            {ticks.map(at => <span key={at} style={{ left: at * scale }}>{clock(at, step < 1)}</span>)}
          </div>
        </div>
        {Array.from({ length: tracks }, (_, row) => tracks - row - 1).map(track => <div className="video-track-row" key={track}>
          <span className="video-track-label">V{track + 1}</span>
          <div className="video-track-lane" data-video-track={track} aria-label={`视频轨 V${track + 1}`}
            onDragOver={event => allowStoryboardDrop(event, editable)} onDrop={event => drop(event, track)}
            onClick={event => { if (event.target === event.currentTarget && duration) onSeek(Math.min(duration, frameTime(timeAt(event.clientX, event.currentTarget)))); }}>
            {clips.filter(clip => clip.track === track).map(original => {
              const clip = moving?.id === original.id ? moving : original;
              return <div key={clip.id} className={`video-sequence-clip ${selectedIds.includes(clip.id) ? 'selected' : ''} ${clip === moving ? 'moving' : ''}`} data-sequence-clip={clip.id}
                style={{ left: clip.at * scale, width: (clip.end - clip.start) * scale, transform: `translateY(calc(${track - clip.track} * var(--video-track-height)))` }}>
              <button type="button" className="video-clip-body" title={`${clip.title} · ${clock(clip.at, true)}`} aria-pressed={selectedIds.includes(clip.id)}
                aria-label={`时间线片段：${clip.title}`} onPointerDown={event => start(event, clip, 'clip')}
                aria-haspopup="menu" aria-expanded={menu?.clipId === clip.id}
                onContextMenu={event => {
                  event.preventDefault();
                  setMenu({ ...menuAnchor(event.currentTarget, event.clientX, event.clientY), clipId: clip.id });
                }}
                onKeyDown={event => {
                  if (!opensMenu(event)) return;
                  event.preventDefault(); event.stopPropagation();
                  setMenu({ ...menuAnchor(event.currentTarget), clipId: clip.id });
                }}
                onClick={event => { if (!event.detail) onSelect(clip, multi || event.shiftKey || event.ctrlKey || event.metaKey); }}
                onDoubleClick={() => onFineTune(clip)}>
                <img src={`/api/thumb/${encodeURIComponent(original.media_id)}?t=${original.start.toFixed(2)}`} alt="" loading="lazy" decoding="async" draggable={false}/>
                <strong>{clip.title}</strong>
              </button>
              {editable && !clip.locked && <>
                <button type="button" className="video-clip-handle in" aria-label={`裁剪 ${clip.title} 入点`} onPointerDown={event => start(event, clip, 'start')}/>
                <button type="button" className="video-clip-handle out" aria-label={`裁剪 ${clip.title} 出点`} onPointerDown={event => start(event, clip, 'end')}/>
              </>}
            </div>; })}
            {!clips.length && track === 0 && <span className="video-track-empty">拖入素材或候选片段</span>}
          </div>
        </div>)}
        {!!duration && <i className="video-timeline-playhead" style={{ left: 32 + Math.min(cursor, duration) * scale }} aria-hidden="true"/>}
      </div>
    </div>
    {menu && menuClip && <ContextMenu x={menu.x} y={menu.y} label="时间线片段操作" id="sequence-action-menu"
      onClose={restore => { if (restore && menu.anchor.isConnected) menu.anchor.focus({ preventScroll: true }); setMenu(undefined); }}
      actions={[
        { label: '定位到片头', icon: <SkipBack size={14}/>, run: () => onSeek(menuClip.at) },
        { label: '原片精调', icon: <Crosshair size={14}/>, run: () => onFineTune(menuClip) },
        { label: '在播放头处分割', icon: <Scissors size={14}/>, unavailable: splitBlocked(menuClip), run: () => split(menuClip) },
        { label: '从序列移除', icon: <Trash2 size={14}/>, unavailable: editBlocked(menuClip), danger: true, run: () => remove(menuClip) },
      ]}/>}
  </section>;
}
