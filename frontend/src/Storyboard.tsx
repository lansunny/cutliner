import { ArrowDownToLine, Check, Crosshair, MessageSquare, Send, Square, Workflow } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { DragEvent, ReactNode } from 'react';
import { formatTimecode as clock } from './editor-state';
import { MAX_ASSEMBLY_SECONDS } from './storyboard-state';
import type { BoardPositions, DropTarget, StoryboardDraft } from './storyboard-state';
import type { StoryboardShot } from './studio-types';
import type { ProjectEvent } from './edit-project';
import type { EditTransport } from './ag-ui-stream';
import StoryboardCanvas from './StoryboardCanvas';
import './storyboard.css';

export type BoardDrop = (event: DragEvent, target: DropTarget) => void;

const toolNames: Record<string, string> = {
  add_shot: '新增镜头', update_shot: '修改镜头', remove_shot: '移除镜头',
  move_shot: '移动镜头', reorder_shots: '重排镜头', assign_candidate: '更换选片',
  select_range: '按原片时间选片', trim_shot: '调整切点', clear_pick: '清除选片',
  lock_shot: '锁定镜头', set_project_options: '修改计划设置', restore_revision: '恢复历史版本',
  add_video_track: '新增视频轨', remove_video_track: '移除空轨', insert_media_clip: '加入素材',
  insert_candidate_clip: '加入候选', move_video_clip: '移动片段', trim_video_clip: '调整切点',
  split_video_clip: '拆分片段', remove_video_clip: '移除片段', rename_video_clip: '重命名片段',
  connect_shots: '连接镜头', update_media: '更新素材库', import_media_path: '导入素材',
  set_workspace_view: '切换工作台视图', layout_storyboard: '整理流程图',
};
const isRejected = (event: ProjectEvent) => event.type === 'tools.rejected' || event.type === 'proposal.conflict';
const recordTypes = new Set(['tools.applied', 'tools.finished', 'plan.ready', 'candidates.ready', 'shot.ready',
  'shot.needs_input', 'run.paused', 'run.cancelled', 'run.failed', 'run.interrupted', 'delivery.ready', 'delivery.stale',
  'user.set_draft', 'user.verify_manual', 'workspace.view', 'catalog.changed']);
const transportLabel: Record<EditTransport, string> = {
  connecting: '正在连接实时流', live: '实时同步', polling: '实时流重连中，暂用轮询',
};

export function GlassField({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <span className={`glass-field lg ${className}`}>{children}</span>;
}

export function GlassCheck({ checked, disabled, onChange, children }: {
  checked: boolean; disabled?: boolean; onChange: (checked: boolean) => void; children: ReactNode;
}) {
  return <label className="glass-check lg">
    <input type="checkbox" checked={checked} disabled={disabled} onChange={e => onChange(e.target.checked)}/>
    <span className="glass-check-mark" aria-hidden="true"><Check size={11} strokeWidth={3}/></span>
    <span>{children}</span>
  </label>;
}

export function StoryboardActivity({ events, shots }: { events: ProjectEvent[]; shots: StoryboardShot[] }) {
  const records = events.filter(e => isRejected(e) || recordTypes.has(e.type)).slice(-12).reverse();
  if (!records.length) return <p className="storyboard-activity-empty">暂无执行记录</p>;
  return <div className="storyboard-activity">
    <ol aria-label="分镜操作记录">
        {records.map(event => {
          const title = shots.find(shot => shot.id === event.shot_id)?.title;
          const tools = (event.payload?.tools ?? []).map(name => toolNames[name]).filter(Boolean);
          return <li key={event.seq} className={isRejected(event) ? 'storyboard-warning' : undefined}>
            <small>v{event.revision}</small>
            <span>{title ? `${title} · ` : ''}{tools.length ? `已提交：${[...new Set(tools)].join('、')}` : event.message}</span>
          </li>;
        })}
    </ol>
  </div>;
}

type StoryboardPanelProps = {
  draft: StoryboardDraft;
  mediaId: string;
  mediaName?: string;
  sequenceDuration: number;
  selected?: StoryboardShot;
  turns: ChatTurn[];
  events: ProjectEvent[];
  disabled: boolean;
  onExport: () => void;
  onPreview: () => void;
  onInstruction: (instruction: string, shot?: StoryboardShot) => Promise<boolean>;
  collaboration?: {
    running: boolean; status: string; message: string; runId?: string; issue?: string; saving: boolean;
    transport?: EditTransport;
    onStop: () => void;
  };
};

export type ChatTurn = { id: string; instruction: string; scope: string; runId?: string; reply?: string };

const chatResults = new Set(['tools.finished', 'run.failed', 'run.cancelled', 'run.paused', 'run.interrupted']);

export function editChatReplies(events: ProjectEvent[]) {
  const replies = new Map<string, string>();
  for (const event of events) if (event.run_id && chatResults.has(event.type)) replies.set(event.run_id, event.message);
  return replies;
}

export function StoryboardBoard({ draft, mediaId, selected, disabled, onSelect, onLayout, onConnect, onDrop, viewCommand }: {
  draft: StoryboardDraft; mediaId: string; selected?: StoryboardShot; disabled: boolean;
  onSelect: (id: string) => void; onLayout: (positions: BoardPositions) => void;
  onConnect: (from: string, to: string) => void; onDrop: BoardDrop;
  viewCommand?: { seq: number; zoom?: number; arrange?: boolean };
}) {
  return <section className="storyboard-board" aria-label="剪辑流程">
    <header className="dock-heading"><Workflow size={15}/><h2>剪辑流程</h2><small>{draft.shots.length}</small></header>
    <StoryboardCanvas draft={draft} mediaId={mediaId} selectedId={selected?.id} editable={Boolean(mediaId) && !disabled}
      onSelect={onSelect} onLayout={onLayout} onConnect={onConnect} onDrop={onDrop} viewCommand={viewCommand}/>
  </section>;
}
export default function StoryboardPanel({
  draft, mediaId, mediaName, sequenceDuration, selected, turns, events, disabled, onExport, onPreview, onInstruction, collaboration,
}: StoryboardPanelProps) {
  const [instruction, setInstruction] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [focusOnShot, setFocusOnShot] = useState(true);
  const transcript = useRef<HTMLDivElement>(null);
  const editable = Boolean(mediaId) && !disabled;
  const missing = draft.shots.some(shot => shot.required && !shot.pick);
  const duration = sequenceDuration;
  const canSend = editable && !collaboration?.running && !collaboration?.saving && !submitting;
  const canExport = canSend && duration > 0 && !missing && duration <= (draft.max_seconds ?? MAX_ASSEMBLY_SECONDS) + 1e-6
    && !collaboration?.issue;
  const output = draft.output?.revision === draft.revision ? draft.output.media : null;
  const focused = focusOnShot ? selected : undefined;
  const context = focused ? `${draft.shots.findIndex(shot => shot.id === focused.id) + 1}. ${focused.title}` : '整条序列';
  const replies = editChatReplies(events);
  const liveMessage = submitting ? '正在提交…' : collaboration?.saving ? '正在保存…' : collaboration?.message;
  const activeTurn = turns.at(-1)?.runId;
  const activeReply = activeTurn ? replies.get(activeTurn) : undefined;
  const endedInChat = Boolean(activeTurn && activeTurn === collaboration?.runId && !collaboration?.running && replies.has(activeTurn));

  useEffect(() => {
    const log = transcript.current;
    if (log) log.scrollTop = log.scrollHeight;
  }, [turns.length, turns.at(-1)?.id, activeReply]);

  async function send() {
    const text = instruction.trim();
    if (!canSend || !text) return;
    setSubmitting(true);
    try {
      if (await onInstruction(text, focused)) setInstruction('');
    } finally { setSubmitting(false); }
  }

  return <section id="edit-chat" className="storyboard-panel storyboard-chat" aria-label="剪辑对话">
    <header className="dock-heading chat-heading"><MessageSquare size={15}/><h2>剪辑对话</h2><small>Agent</small>
      {collaboration?.transport && <i className={`storyboard-sync ${collaboration.transport}`}
        role="img" title={transportLabel[collaboration.transport]} aria-label={transportLabel[collaboration.transport]}/>}
      {collaboration?.running && collaboration.status !== 'cancelling' && <button type="button" className="storyboard-button icon-board lg"
        aria-label="停止任务" title="停止任务" onClick={collaboration.onStop}><Square size={13}/></button>}
    </header>
    <div className="chat-scope">
      <span className="chat-media" title={mediaName}>{mediaName || '未选择素材'}</span>
      {selected && <button type="button" title={focused ? '切换为整条序列' : '切换为当前镜头'} aria-label="限定当前镜头"
        aria-pressed={Boolean(focused)} onClick={() => setFocusOnShot(value => !value)}><Crosshair size={12}/><span title={context}>{context}</span></button>}
    </div>
    <div className="chat-transcript" ref={transcript} role="log" aria-label="当前素材对话" tabIndex={0}>
      {turns.map(turn => {
        const reply = turn.reply ?? (turn.runId ? replies.get(turn.runId) : undefined);
        return <div className="chat-turn" key={turn.id}>
          <div className="chat-user"><small>{turn.scope}</small><p>{turn.instruction}</p></div>
          {reply && <div className="chat-agent"><small>Agent</small><p>{reply}</p></div>}
        </div>;
      })}
      {liveMessage && !endedInChat && <div className="chat-agent chat-live"><small>Agent</small><p>{liveMessage}</p></div>}
    </div>
    <form className="storyboard-composer" onSubmit={e => { e.preventDefault(); void send(); }}>
      <GlassField><textarea id="edit-instruction" aria-label="剪辑指令" value={instruction} onChange={event => setInstruction(event.target.value)}
        rows={2} maxLength={2000} placeholder={focused ? '描述要如何修改当前镜头…' : '描述你想要的剪辑…'} disabled={!editable}
        onKeyDown={event => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
            event.preventDefault();
            void send();
          }
        }}/></GlassField>
      <div className="storyboard-footer">
        <span title={collaboration?.issue}>{collaboration?.issue || (duration > 0 ? clock(duration, true) : '')}</span>
        {output ? <><button type="button" className="storyboard-button lg" onClick={onPreview}>播放成片</button>
          <a className="storyboard-button lg" href={output.url} download={output.filename}><ArrowDownToLine size={14}/>下载</a></>
          : duration > 0 && <button type="button" className="storyboard-button lg" disabled={!canExport} onClick={onExport}>确认导出</button>}
        <button type="submit" className="storyboard-button primary-board lg" disabled={!canSend || !instruction.trim()}><Send size={14}/>发送</button>
      </div>
    </form>
  </section>;
}
