import { LockKeyholeOpen, Scissors } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { PointerEvent } from 'react';

type Range = [number, number];
type Props = {
  range?: Range; duration: number; fps: number; position: number; anchorPosition: number; label?: string;
  mediaId?: string; showFrames?: boolean;
  disabled: boolean; locked?: boolean;
  onSeek: (at: number) => void;
  onNavigate: (at: number) => void;
  onChange: (range: Range) => void;
  onUnlock: () => void;
};

function time(seconds: number, millis = true) {
  const ms = Math.max(0, Math.round(seconds * 1000));
  const parts = [Math.floor(ms / 3600000), Math.floor(ms / 60000) % 60, Math.floor(ms / 1000) % 60];
  return parts.map(value => String(value).padStart(2, '0')).join(':') + (millis ? `.${String(ms % 1000).padStart(3, '0')}` : '');
}

export default function CutRuler({ range, duration, fps, position, anchorPosition, label, mediaId, showFrames,
  disabled, locked, onSeek, onNavigate, onChange, onUnlock }: Props) {
  const bar = useRef<HTMLDivElement>(null);
  const overviewPointer = useRef<number | null>(null);
  const grip = useRef<{ pointer: number; side?: 0 | 1; window: Range; original: Range; next: Range; offset: number } | null>(null);
  const [drag, setDrag] = useState<{ window: Range; range: Range }>();
  const quantum = 1 / (fps > 0 ? fps : 25);
  const minimum = Math.max(.1, quantum);
  const anchor = Math.max(0, Math.min(anchorPosition, Math.max(0, duration - 4)));
  const bounds: Range = range ?? [anchor, Math.min(duration, anchor + 4)];
  const margin = Math.max(2, (bounds[1] - bounds[0]) * .25);
  const window: Range = drag?.window ?? [Math.max(0, bounds[0] - margin), Math.min(duration, bounds[1] + margin)];
  const active = drag?.range ?? bounds;
  const width = Math.max(.001, window[1] - window[0]);
  const pct = (at: number) => Math.max(0, Math.min(100, 100 * (at - window[0]) / width));
  const mutable = !disabled && !locked && duration >= minimum;
  const coordinate = (at: number) => Math.max(0, Math.min(100, 100 * at / (duration || 1)));
  const [filmstrip, setFilmstrip] = useState<{ key: string; frames: number[] }>();
  const filmKey = `${mediaId}/${window[0].toFixed(2)}/${window[1].toFixed(2)}`;
  useEffect(() => {
    if (!showFrames || !mediaId || duration <= 0) return;
    const timeout = setTimeout(() => setFilmstrip({ key: filmKey, frames: [0.1, .3, .5, .7, .9].map(fraction =>
      Math.min(Math.max(0, duration - .04), Math.round((window[0] + width * fraction) * 4) / 4)) }), 140);
    return () => clearTimeout(timeout);
  }, [filmKey, showFrames, mediaId, duration]);

  function navigate(event: PointerEvent<HTMLButtonElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    if (!bounds.width) return;
    onNavigate(duration * Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)));
  }

  function atX(x: number, visible: Range, clamp: boolean) {
    const rect = bar.current?.getBoundingClientRect();
    const offset = rect?.width ? (x - rect.left) / rect.width : 0;
    const ratio = clamp ? Math.max(0, Math.min(1, offset)) : offset;
    return visible[0] + (visible[1] - visible[0]) * ratio;
  }

  function edge(original: Range, side: 0 | 1, at: number): Range {
    const frame = Math.round(at / quantum) * quantum;
    return side === 0
      ? [Math.max(0, Math.min(original[1] - minimum, frame)), original[1]]
      : [original[0], Math.min(duration, Math.max(original[0] + minimum, frame))];
  }

  function start(event: PointerEvent<HTMLElement>, side?: 0 | 1) {
    if (disabled || (side !== undefined && !mutable) || event.button !== 0 || grip.current) return;
    event.preventDefault(); event.stopPropagation();
    if (side !== undefined) event.currentTarget.focus({ preventScroll: true });
    event.currentTarget.setPointerCapture(event.pointerId);
    const at = atX(event.clientX, window, side === undefined);
    grip.current = { pointer: event.pointerId, side, window, original: active, next: active, offset: side === undefined ? 0 : active[side] - at };
    if (side === undefined) onSeek(at);
    setDrag({ window, range: active });
  }

  function move(event: PointerEvent) {
    const current = grip.current;
    if (!current || current.pointer !== event.pointerId) return;
    const at = atX(event.clientX, current.window, current.side === undefined);
    if (current.side === undefined) { onSeek(at); return; }
    const next = edge(current.original, current.side, Math.max(current.window[0], Math.min(current.window[1], at + current.offset)));
    if (next[current.side] === current.next[current.side]) return;
    current.next = next;
    setDrag({ window: current.window, range: next });
    onSeek(next[current.side]);
  }

  function finish(event: PointerEvent, save: boolean) {
    const current = grip.current;
    if (!current || event.pointerId !== current.pointer) return;
    event.stopPropagation();
    grip.current = null;
    setDrag(undefined);
    if (save && current.side !== undefined && current.next[current.side] !== current.original[current.side]) onChange(current.next);
  }

  return <section className="cut-ruler-panel" aria-label="片段时间条">
    <div className="cut-ruler-heading"><Scissors size={14}/><h2>原片时间线</h2>
      {label && <span title={label}>{label}</span>}
      {locked && <button type="button" className="storyboard-button icon-board lg" aria-label="解锁当前镜头" title="解锁当前镜头"
        onClick={onUnlock} disabled={disabled}><LockKeyholeOpen size={13}/></button>}
    </div>
    <div className="cut-ruler-values">
      <span>入点 <strong>{time(active[0])}</strong></span>
      <span>出点 <strong>{time(active[1])}</strong></span>
      <span>时长 <strong>{Math.max(0, active[1] - active[0]).toFixed(2)} s</strong></span>
    </div>
    <div className="source-track-overview">
      <span className="source-track-label" aria-hidden="true">V1</span>
      <button type="button" role="slider" className="source-overview-track" aria-label="原片全长定位" aria-valuemin={0}
        aria-valuemax={duration} aria-valuenow={Math.min(Math.max(position, 0), duration)} aria-valuetext={time(position)}
        disabled={disabled || !duration} onPointerDown={event => {
          if (event.button !== 0) return;
          event.currentTarget.focus(); event.currentTarget.setPointerCapture(event.pointerId);
          overviewPointer.current = event.pointerId; navigate(event);
        }} onPointerMove={event => { if (overviewPointer.current === event.pointerId) navigate(event); }}
        onLostPointerCapture={() => { overviewPointer.current = null; }} onKeyDown={event => {
          const step = event.shiftKey ? 10 : 1;
          const next = event.key === 'Home' ? 0 : event.key === 'End' ? duration
            : event.key === 'ArrowLeft' ? position - step : event.key === 'ArrowRight' ? position + step : undefined;
          if (next === undefined) return;
          event.preventDefault(); event.stopPropagation(); onNavigate(Math.max(0, Math.min(duration, next)));
        }}>
        <span className="source-overview-selection" style={{ left: `${coordinate(active[0])}%`, width: `${coordinate(active[1]) - coordinate(active[0])}%` }}/>
        <i className="source-overview-cursor" style={{ left: `${coordinate(position)}%` }}/>
      </button>
      <span className="source-track-end">{time(duration, false)}</span>
    </div>
    <div ref={bar} className={`cut-ruler ${range || drag ? 'assigned' : ''}`} aria-label="拖动时间尺定位播放头" aria-disabled={disabled}
      onPointerDown={event => start(event)} onPointerMove={move}
      onPointerUp={event => finish(event, true)} onPointerCancel={event => finish(event, false)}
      onLostPointerCapture={event => finish(event, false)}>
      {mediaId && showFrames && filmstrip?.key === filmKey && <div className="cut-ruler-filmstrip" aria-hidden="true">
        {filmstrip.frames.map((seconds, index) => <img key={index} src={`/api/thumb/${encodeURIComponent(mediaId)}?t=${seconds.toFixed(2)}`}
          loading="lazy" alt="" draggable={false} decoding="async"/>)}
      </div>}
      <div className="cut-ruler-fill" style={{ left: `${pct(active[0])}%`, width: `${pct(active[1]) - pct(active[0])}%` }}/>
      {position >= window[0] && position <= window[1] && <i className="cut-ruler-playhead" style={{ left: `${pct(position)}%` }}/>}
      {([0, 1] as const).map(side => <button key={side} type="button" role="slider" className={`cut-ruler-grip side-${side}`}
        style={{ left: `${pct(active[side])}%` }} aria-label={side ? '出点' : '入点'} aria-orientation="horizontal"
        aria-valuemin={side ? active[0] + minimum : 0} aria-valuemax={Math.max(side ? active[0] + minimum : 0, side ? duration : active[1] - minimum)}
        aria-valuenow={active[side]} aria-valuetext={time(active[side])} disabled={!mutable}
        onPointerDown={event => start(event, side)} onPointerMove={move} onPointerUp={event => finish(event, true)}
        onKeyDown={event => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
          event.stopPropagation(); event.preventDefault();
          const next = edge(active, side, active[side] + (event.key === 'ArrowRight' ? 1 : -1) * quantum * (event.shiftKey ? 10 : 1));
          if (next[side] !== active[side]) { onSeek(next[side]); onChange(next); }
        }}/>)}
    </div>
    <div className="cut-ruler-scale" aria-hidden="true">{[0, .25, .5, .75, 1].map(t => <span key={t}>{time(window[0] + width * t, false)}</span>)}</div>
  </section>;
}
