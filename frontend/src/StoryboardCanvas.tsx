import { Film, LayoutGrid, Maximize, ZoomIn, ZoomOut } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import type { BoardDrop } from './Storyboard';
import { allowStoryboardDrop, BOARD_END, BOARD_START, storyboardThumb } from './storyboard-state';
import type { BoardPoint, BoardPositions, StoryboardDraft } from './storyboard-state';

const NODE_WIDTH = 110;
const NODE_HEIGHT = 86;
const EDGE = 31;
const WORLD_LIMIT = 4800;
const origin = { x: 24, y: 134 };

type Gesture = {
  pointer: number;
  id: string;
  kind: 'move' | 'wire' | 'pan';
  start: BoardPoint;
  node?: BoardPoint;
  pointerAt?: BoardPoint;
  scroll?: BoardPoint;
  moved: boolean;
};

type CanvasProps = {
  draft: StoryboardDraft;
  mediaId: string;
  selectedId?: string;
  editable: boolean;
  onSelect: (id: string) => void;
  onLayout: (positions: BoardPositions) => void;
  onConnect: (from: string, to: string) => void;
  onDrop: BoardDrop;
  viewCommand?: { seq: number; zoom?: number; arrange?: boolean };
};

function layout(draft: StoryboardDraft, width: number) {
  const columns = Math.max(1, Math.floor((width - 2 * EDGE + 26) / (NODE_WIDTH + 26)));
  const placed: BoardPositions = {};
  const missing: BoardPositions = {};
  for (const { id } of draft.shots) {
    const point = draft.positions?.[id];
    if (point && Number.isFinite(point.x) && Number.isFinite(point.y)) placed[id] = point;
  }
  let cell = 0;
  for (const { id } of draft.shots) {
    if (placed[id]) continue;
    let point: BoardPoint;
    do {
      const row = Math.floor(cell / columns), offset = cell % columns;
      const col = row % 2 ? columns - 1 - offset : offset;
      point = { x: EDGE + col * (NODE_WIDTH + 26), y: 49 + row * 117 };
      cell += 1;
    } while (Object.values(placed).some(other =>
      Math.abs(other.x - point.x) < NODE_WIDTH + 12 && Math.abs(other.y - point.y) < NODE_HEIGHT + 10));
    placed[id] = point;
    missing[id] = point;
  }
  return { placed, missing };
}

function wirePath(from: BoardPoint, to: BoardPoint, canvasHeight?: number) {
  if (canvasHeight && from.x > to.x && Math.abs(from.y - to.y) < NODE_HEIGHT) {
    // A right-to-left link on the same row otherwise disappears behind its nodes.
    const clearance = NODE_HEIGHT / 2 + 13;
    const below = Math.max(from.y, to.y) + clearance;
    const lane = below < canvasHeight - 8 ? below : Math.min(from.y, to.y) - clearance;
    return `M ${from.x} ${from.y} C ${from.x + 24} ${from.y}, ${from.x + 24} ${lane}, ${from.x} ${lane} H ${to.x} C ${to.x - 24} ${lane}, ${to.x - 24} ${to.y}, ${to.x} ${to.y}`;
  }
  const bend = Math.min(76, Math.max(12, Math.abs(to.x - from.x) * .35));
  return `M ${from.x} ${from.y} C ${from.x + bend} ${from.y}, ${to.x - bend} ${to.y}, ${to.x} ${to.y}`;
}

export default function StoryboardCanvas({ draft, mediaId, selectedId, editable, onSelect, onLayout, onConnect, onDrop, viewCommand }: CanvasProps) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const worldRef = useRef<HTMLDivElement>(null);
  const gesture = useRef<Gesture | null>(null);
  const frame = useRef<number | undefined>(undefined);
  const suppressClick = useRef('');
  const [viewport, setViewport] = useState({ width: 440, height: 290, measured: false });
  const [zoom, setZoom] = useState(.87);
  const [panning, setPanning] = useState(false);
  const [moving, setMoving] = useState<{ id: string; point: BoardPoint }>();
  const [wire, setWire] = useState<{ id: string; point: BoardPoint; target?: string }>();
  const [armed, setArmed] = useState<string>();

  useLayoutEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const measure = () => {
      const width = el.clientWidth, height = el.clientHeight;
      if (!width || !height) return;
      setViewport(old => old.measured && old.width === width && old.height === height ? old : { width, height, measured: true });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const { placed, missing } = layout(draft, Math.max(330, viewport.width / zoom));
  useLayoutEffect(() => {
    if (viewport.measured && Object.keys(missing).length) onLayout(missing);
  }, [viewport.measured, missing, onLayout]);

  useEffect(() => () => { if (frame.current !== undefined) cancelAnimationFrame(frame.current); }, []);

  const used = Object.values(placed);
  const rightEdge = Math.max(170, ...used.map(point => point.x + NODE_WIDTH));
  const lowerEdge = Math.max(175, ...used.map(point => point.y + NODE_HEIGHT));
  const width = Math.max(viewport.width / zoom + 65, rightEdge + 140, moving ? moving.point.x + NODE_WIDTH + 160 : 0);
  const height = Math.max(viewport.height / zoom + 65, lowerEdge + 105, moving ? moving.point.y + NODE_HEIGHT + 160 : 0);
  const tailId = draft.shots.at(-1)?.id;
  const tailCorner = tailId ? placed[tailId] : undefined;
  const sink = { x: (tailCorner?.x ?? Math.max(120, viewport.width / zoom - NODE_WIDTH - 44)) + NODE_WIDTH + 24,
    y: tailCorner ? tailCorner.y + NODE_HEIGHT / 2 : 176 };
  const coord = (id: string) => moving?.id === id ? moving.point : placed[id];
  const outputOf = (id: string) => id === BOARD_START ? origin : { x: coord(id).x + NODE_WIDTH, y: coord(id).y + NODE_HEIGHT / 2 };
  const inputOf = (id: string) => id === BOARD_END ? sink : { x: coord(id).x, y: coord(id).y + NODE_HEIGHT / 2 };
  const order = [BOARD_START, ...draft.shots.map(shot => shot.id), BOARD_END];

  function relative(clientX: number, clientY: number) {
    const bounds = worldRef.current?.getBoundingClientRect();
    return { x: (clientX - (bounds?.left ?? 0)) / zoom, y: (clientY - (bounds?.top ?? 0)) / zoom };
  }

  function bounded(point: BoardPoint) {
    return {
      x: Math.round(Math.max(8, Math.min(WORLD_LIMIT - NODE_WIDTH, point.x))),
      y: Math.round(Math.max(8, Math.min(WORLD_LIMIT - NODE_HEIGHT, point.y))),
    };
  }

  function findInput(clientX: number, clientY: number) {
    const port = document.elementFromPoint(clientX, clientY)?.closest<HTMLElement>('[data-board-input]');
    return port && worldRef.current?.contains(port) ? port.dataset.boardInput : undefined;
  }

  function start(event: PointerEvent<HTMLElement>, id: string, kind: 'move' | 'wire', point?: BoardPoint) {
    if (!editable || event.button !== 0 || gesture.current) return;
    event.stopPropagation();
    suppressClick.current = '';
    gesture.current = { pointer: event.pointerId, id, kind, start: relative(event.clientX, event.clientY), node: point, moved: false };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function commitPosition(current: Gesture, x: number, y: number) {
    const where = relative(x, y);
    return bounded({ x: (current.node?.x ?? 0) + where.x - current.start.x, y: (current.node?.y ?? 0) + where.y - current.start.y });
  }

  function autoPan() {
    frame.current = undefined;
    const current = gesture.current, viewport = viewportRef.current;
    if (!current || current.kind !== 'move' || !current.pointerAt || !viewport) return;
    const rect = viewport.getBoundingClientRect();
    const { x, y } = current.pointerAt;
    const velocity = (value: number, low: number, high: number) => value < low + 23 ? -5 : value > high - 23 ? 5 : 0;
    const dx = velocity(x, rect.left, rect.right), dy = velocity(y, rect.top, rect.bottom);
    const beforeX = viewport.scrollLeft, beforeY = viewport.scrollTop;
    if (dx || dy) {
      viewport.scrollBy(dx, dy);
      if (beforeX !== viewport.scrollLeft || beforeY !== viewport.scrollTop) setMoving({ id: current.id, point: commitPosition(current, x, y) });
    }
    frame.current = requestAnimationFrame(autoPan);
  }

  function pan(event: PointerEvent<HTMLDivElement>) {
    const viewport = viewportRef.current;
    if (event.button !== 0 || !viewport || gesture.current || (event.target as HTMLElement).closest('button,.storyboard-node')) return;
    gesture.current = { pointer: event.pointerId, id: '', kind: 'pan', start: { x: event.clientX, y: event.clientY },
      scroll: { x: viewport.scrollLeft, y: viewport.scrollTop }, moved: false };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    const current = gesture.current;
    if (!current || current.pointer !== event.pointerId) return;
    if (current.kind === 'pan' && current.scroll && viewportRef.current) {
      const dx = event.clientX - current.start.x, dy = event.clientY - current.start.y;
      if (!current.moved && Math.hypot(dx, dy) < 4) return;
      current.moved = true;
      setPanning(true);
      viewportRef.current.scrollTo(current.scroll.x - dx, current.scroll.y - dy);
      return;
    }
    const point = relative(event.clientX, event.clientY);
    const dx = point.x - current.start.x, dy = point.y - current.start.y;
    if (!current.moved && Math.hypot(dx, dy) < 4) return;
    current.moved = true;
    if (current.kind === 'move' && current.node) {
      current.pointerAt = { x: event.clientX, y: event.clientY };
      setMoving({ id: current.id, point: commitPosition(current, event.clientX, event.clientY) });
      if (frame.current === undefined) frame.current = requestAnimationFrame(autoPan);
    } else {
      setArmed(undefined);
      setWire({ id: current.id, point, target: findInput(event.clientX, event.clientY) });
    }
  }

  function cancel(event: PointerEvent<HTMLDivElement>) {
    if (gesture.current?.pointer !== event.pointerId) return;
    gesture.current = null;
    if (frame.current !== undefined) { cancelAnimationFrame(frame.current); frame.current = undefined; }
    setMoving(undefined);
    setWire(undefined);
    setPanning(false);
  }

  function stop(event: PointerEvent<HTMLDivElement>) {
    const current = gesture.current;
    if (!current || current.pointer !== event.pointerId) return;
    cancel(event);
    if (!current.moved || !editable || current.kind === 'pan') return;
    suppressClick.current = current.id;
    if (current.kind === 'move' && current.node) {
      onLayout({ [current.id]: commitPosition(current, event.clientX, event.clientY) });
    } else {
      const target = findInput(event.clientX, event.clientY);
      if (target && target !== current.id) onConnect(current.id, target);
    }
  }

  function consumeClick(id: string, detail: number) {
    if (detail === 0 || suppressClick.current !== id) return false;
    suppressClick.current = '';
    return true;
  }

  function port(id: string, type: 'input' | 'output', label: string, point?: BoardPoint) {
    const canConnect = type === 'input' && (wire?.target === id || Boolean(armed && armed !== id));
    return <button type="button" className={`storyboard-port graph-${type} ${point ? 'graph-terminal' : ''}`}
      data-board-input={type === 'input' ? id : undefined} data-board-output={type === 'output' ? id : undefined}
      data-connectable={canConnect} aria-pressed={type === 'output' ? armed === id : undefined}
      style={point ? { left: point.x, top: point.y } : undefined} aria-label={label} title={label} disabled={!editable}
      onPointerDown={event => {
        if (type === 'output') start(event, id, 'wire');
        else event.stopPropagation();
      }}
      onClick={event => {
        if (consumeClick(id, event.detail)) return;
        if (type === 'output') setArmed(old => old === id ? undefined : id);
        else if (armed) { if (armed !== id) onConnect(armed, id); setArmed(undefined); }
      }}><span/></button>;
  }

  function fit(positions: BoardPositions) {
    const extentX = Math.max(265, ...Object.values(positions).map(point => point.x + NODE_WIDTH + 42));
    const extentY = Math.max(190, ...Object.values(positions).map(point => point.y + NODE_HEIGHT + 26));
    setZoom(Math.max(.18, Math.min(1, viewport.width / extentX, viewport.height / extentY)));
    viewportRef.current?.scrollTo(0, 0);
  }

  function arrange() {
    const { placed: positions } = layout({ ...draft, positions: {} }, Math.max(280, Math.min(690, viewport.width * 1.42)));
    onLayout(positions);
    fit(positions);
  }

  useEffect(() => {
    if (!viewCommand) return;
    if (viewCommand.arrange && editable) arrange();
    if (viewCommand.zoom !== undefined) setZoom(viewCommand.zoom);
    // One-time view action, not a constraint on subsequent manual movement.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewCommand]);

  return <div className="storyboard-canvas-shell">
    <div className="board-view-tools" aria-label="画布视图">
      <button type="button" aria-label="缩小流程图" title="缩小" onClick={() => setZoom(value => Math.max(.18, value / 1.18))}><ZoomOut size={13}/></button>
      <button type="button" aria-label="放大流程图" title="放大" onClick={() => setZoom(value => Math.min(1.5, value * 1.18))}><ZoomIn size={13}/></button>
      <button type="button" aria-label="适应流程图" title="适应画布" onClick={() => fit(placed)}><Maximize size={13}/></button>
      <button type="button" aria-label="自动整理流程图" title="自动整理" disabled={!editable || !draft.shots.length} onClick={arrange}><LayoutGrid size={13}/></button>
    </div>
    <div ref={viewportRef} className="storyboard-canvas" aria-label="分镜流程" tabIndex={0}
    onKeyDown={event => { if (event.key === 'Escape') { setArmed(undefined); event.stopPropagation(); } }}>
    <div ref={worldRef} className="storyboard-graph" style={{ width, height, zoom }} data-moving={Boolean(moving)} data-panning={panning}
      onPointerDown={pan} onPointerMove={move} onPointerUp={stop} onPointerCancel={cancel} onLostPointerCapture={cancel}
      onDragOver={event => allowStoryboardDrop(event, editable)} onDrop={event => {
        const point = relative(event.clientX, event.clientY);
        onDrop(event, { position: bounded({ x: point.x - NODE_WIDTH / 2, y: point.y - NODE_HEIGHT / 2 }) });
      }}>
      <svg width={width} height={height} className="storyboard-wires" aria-hidden="true">
        {draft.shots.length > 0 && order.slice(1).map((to, i) => {
          const from = order[i];
          return <path key={`${from}-${to}`} d={wirePath(outputOf(from), inputOf(to), height)}
            data-from={from} data-to={to} className={selectedId === from || selectedId === to ? 'selected-wire' : ''}/>;
        })}
        {wire && (wire.id === BOARD_START || placed[wire.id]) && <path className="pending-wire" d={wirePath(outputOf(wire.id), wire.point)}/>}
      </svg>
      {port(BOARD_START, 'output', '顺序起点输出端口', origin)}
      {port(BOARD_END, 'input', '顺序终点输入端口', sink)}
      {!draft.shots.length && <div className="storyboard-empty">拖入候选片段</div>}
      {draft.shots.map((shot, i) => <article key={shot.id} className={`storyboard-node ${shot.id === selectedId ? 'is-selected' : ''}`}
        style={{ left: coord(shot.id).x, top: coord(shot.id).y, width: NODE_WIDTH, height: NODE_HEIGHT }}
        data-shot={shot.id} data-editable={editable} onDragOver={event => allowStoryboardDrop(event, editable)}
        onDrop={event => onDrop(event, { assignId: shot.id, position: coord(shot.id) })}>
        <button type="button" className="storyboard-node-select" aria-pressed={selectedId === shot.id}
          aria-label={`选中分镜 ${i + 1}：${shot.title}`}
          aria-keyshortcuts="ArrowLeft ArrowRight ArrowUp ArrowDown"
          onPointerDown={event => start(event, shot.id, 'move', coord(shot.id))}
          onKeyDown={event => {
            const offset = { ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, -12], ArrowDown: [0, 12] }[event.key];
            if (!editable || !offset) return;
            event.preventDefault();
            const point = coord(shot.id);
            onLayout({ [shot.id]: bounded({ x: point.x + offset[0], y: point.y + offset[1] }) });
          }}
          onClick={event => { if (!consumeClick(shot.id, event.detail)) onSelect(shot.id); }}>
          <span className="storyboard-node-image">{shot.pick ? <img draggable={false} src={storyboardThumb(mediaId, shot)} alt=""/> : <Film size={17}/>}</span>
          <span className="storyboard-node-label"><span className="storyboard-node-index">{String(i + 1).padStart(2, '0')}</span>
            <strong title={shot.title}>{shot.title || '未命名镜头'}</strong></span>
          <small>{shot.pick ? `${(shot.pick.end - shot.pick.start).toFixed(1)}s` : shot.required ? '必选 · 未选片' : '可选 · 未选片'}</small>
        </button>
        {port(shot.id, 'input', `镜头 ${i + 1} 输入端口`)}
        {port(shot.id, 'output', `镜头 ${i + 1} 输出端口`)}
      </article>)}
    </div>
    </div>
  </div>;
}
