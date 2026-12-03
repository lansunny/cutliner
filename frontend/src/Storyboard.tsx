import { Archive, ArrowDownToLine, Check, Crosshair, LoaderCircle, MessageSquare, Send, Square, Workflow } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { DragEvent, ReactNode } from 'react';
import { formatTimecode as clock } from './editor-state';
import { MAX_ASSEMBLY_SECONDS } from './storyboard-state';
import type { BoardPositions, DropTarget, StoryboardDraft } from './storyboard-state';
import type { StoryboardShot } from './studio-types';
import type { EditBinding, EditExecution, ProjectEvent } from './edit-project';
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
  selectedClips: { id: string; title: string; shot_id?: string | null }[];
  turns: ChatTurn[];
  events: ProjectEvent[];
  disabled: boolean;
  onExport: () => void;
  onPreview: () => void;
  onInstruction: (instruction: string, target: InstructionTarget) => Promise<boolean>;
  onOpenArchives?: (ids: string[]) => void;
  onLoadEarlier?: () => Promise<void>;
  onNewProject?: (goal: string, original: string) => Promise<void>;
  seed?: { value: string };
  collaboration?: {
    running: boolean; status: string; message: string; runId?: string; issue?: string; saving: boolean;
    transport?: EditTransport;
    onStop: () => void;
  };
};

export type InstructionTarget = { shot?: StoryboardShot; clipIds: string[] };
export type ChatTurn = { id: string; instruction: string; scope: string; runId?: string; reply?: string;
  modelReply?: string | null; receipt?: string | null;
  status?: string; binding?: EditBinding; execution?: EditExecution;
  suggestion?: { goal: string }; attachments?: { label: string; url: string; filename: string }[] };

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
  draft, mediaId, mediaName, sequenceDuration, selected, selectedClips, turns, events, disabled, onExport, onPreview, onInstruction, collaboration,
  onLoadEarlier, onNewProject, onOpenArchives, seed,
}: StoryboardPanelProps) {
  const [instruction, setInstruction] = useState(seed?.value || '');
  const [submitting, setSubmitting] = useState(false);
  const [useSelection, setUseSelection] = useState(true);
  const transcript = useRef<HTMLDivElement>(null);
  const editable = Boolean(mediaId) && !disabled;
  const missing = draft.shots.some(shot => shot.required && !shot.pick);
  const duration = sequenceDuration;
  const canSend = editable && !collaboration?.running && !collaboration?.saving && !submitting;
  const canExport = canSend && duration > 0 && !missing && duration <= (draft.max_seconds ?? MAX_ASSEMBLY_SECONDS) + 1e-6
    && !collaboration?.issue;
  const output = draft.output?.revision === draft.revision ? draft.output.media : null;
  const hasSelection = selectedClips.length > 0 || Boolean(selected);
  const scoped = useSelection && hasSelection;
  const clipIds = scoped ? selectedClips.map(clip => clip.id) : [];
  const linkedShotId = clipIds.length === 1 ? selectedClips[0].shot_id : undefined;
  const focused = !scoped ? undefined : clipIds.length
    ? draft.shots.find(shot => shot.id === linkedShotId) : selected;
  const context = clipIds.length > 1 ? `已选 ${clipIds.length} 个片段`
    : clipIds.length === 1 ? selectedClips[0].title || '所选片段' : focused?.title || '整条序列';
  const selectionNames = selectedClips.map(clip => clip.title).filter(Boolean).join('、');
  const replies = useMemo(() => editChatReplies(events), [events]);
  const byRun = useMemo(() => {
    const details = new Map<string, { binding?: EditBinding; conflict?: boolean; archives?: string[] }>();
    for (const event of events) {
      if (!event.run_id) continue;
      const facts = details.get(event.run_id) ?? {};
      if (event.type === 'target.resolved' && event.payload?.state && Array.isArray(event.payload.targets)) {
        facts.binding = { state: event.payload.state, targets: event.payload.targets, revision: event.revision };
      } else if (event.type === 'proposal.conflict') facts.conflict = true;
      else if (event.type === 'tools.applied' && event.archive_ids?.length) {
        facts.archives = [...new Set([...(facts.archives ?? []), ...event.archive_ids])];
      }
      details.set(event.run_id, facts);
    }
    return details;
  }, [events]);
  const liveMessage = submitting ? '正在提交…' : collaboration?.saving ? '正在保存…' : collaboration?.message;
  const activeTurn = turns.at(-1)?.runId;
  const activeReply = activeTurn ? replies.get(activeTurn) : undefined;
  const endedInChat = Boolean(activeTurn && activeTurn === collaboration?.runId && !collaboration?.running &&
    (replies.has(activeTurn) || turns.at(-1)?.reply));

  useEffect(() => { if (seed) setInstruction(seed.value); }, [seed]);

  useEffect(() => {
    const log = transcript.current;
    if (log) log.scrollTop = log.scrollHeight;
  }, [turns.length, turns.at(-1)?.id, activeReply]);

  async function send() {
    const text = instruction;
    if (!canSend || !text.trim()) return;
    setSubmitting(true);
    try {
      if (await onInstruction(text, { shot: focused, clipIds })) setInstruction('');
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
      {hasSelection && <button type="button" className="cl-control" title={scoped ? '切换为整条序列' : '切换为当前选择'} aria-label="限定当前选择"
        aria-pressed={scoped} onClick={() => setUseSelection(value => !value)}><Crosshair size={12}/><span title={scoped && selectionNames ? selectionNames : context}>{context}</span></button>}
      {!hasSelection && <span className="chat-scope-empty">整条序列</span>}
    </div>
    <div className="chat-transcript" ref={transcript} role="log" aria-label="当前项目对话" tabIndex={0}>
      {onLoadEarlier && <button type="button" className="storyboard-button lg" onClick={() => void onLoadEarlier()}>更早的对话</button>}
      {turns.map(turn => {
        const facts = turn.runId ? byRun.get(turn.runId) : undefined;
        const binding = turn.binding?.state && turn.binding.state !== 'unresolved' ? turn.binding : facts?.binding ?? turn.binding;
        const receipt = (turn.receipt === undefined ? turn.reply : turn.receipt)
          ?? (turn.execution !== 'answer' && turn.runId ? replies.get(turn.runId) : undefined);
        const archives = binding?.targets.length ? binding.targets : facts?.archives ?? [];
        const waiting = turn.status === 'running' && (!receipt && !turn.execution);
        const status = facts?.conflict ? '版本冲突' : turn.status === 'cancelled' ? '已停止'
          : turn.status === 'paused' ? '已暂停' : turn.status === 'interrupted' ? '已中断'
          : turn.status === 'failed' || turn.status === 'rejected' ? '未完成'
          : turn.execution === 'committed' ? '已提交'
          : binding?.state === 'ambiguous' ? '待确认对象' : turn.execution === 'pending' ? '待确认'
          : waiting ? '处理中' : null;
        const hasWarning = Boolean(status && status !== '已提交' && status !== '处理中');
        const showReceipt = Boolean(receipt && receipt !== turn.modelReply);
        return <div className="chat-turn" key={turn.id}>
          <div className="chat-user"><small>{turn.scope}</small><p>{turn.instruction}</p></div>
          {(status || (archives.length > 0 && onOpenArchives)) && <div className="chat-turn-meta">
            {status && <span className={hasWarning ? 'chat-state warning' : turn.execution === 'committed' ? 'chat-state committed' : 'chat-state'}>{status}</span>}
            {archives.length > 0 && onOpenArchives && <button type="button" className="chat-archive-link lg"
              onClick={() => onOpenArchives(archives)}><Archive size={12}/>{archives.length > 1 ? `片段档案 · ${archives.length}` : '片段档案'}</button>}
          </div>}
          {showReceipt && <div className="chat-agent"><small>执行回执</small><p>{receipt}</p></div>}
          {turn.modelReply && (showReceipt
            ? <details className="chat-agent"><summary>查看模型原答复</summary><p>{turn.modelReply}</p></details>
            : <div className="chat-agent"><small>Agent</small><p>{turn.modelReply}</p></div>)}
          {turn.attachments?.map(item => <a key={item.url} className="storyboard-button lg" href={item.url} download={item.filename}>{item.label}</a>)}
          {turn.suggestion && onNewProject && turn.id === turns.at(-1)?.id && <div className="project-buttons">
            <button type="button" className="storyboard-button lg" disabled={!canSend}
              onClick={() => void onNewProject(turn.suggestion!.goal, turn.instruction)}>新建项目</button>
            <button type="button" className="storyboard-button lg" disabled={!canSend}
              onClick={() => setInstruction(`继续当前项目：${turn.suggestion!.goal}`)}>继续当前项目</button>
          </div>}
        </div>;
      })}
      {liveMessage && !endedInChat && <div className="chat-agent chat-live"><small>Agent</small><p>{liveMessage}</p></div>}
    </div>
    <form className="storyboard-composer" onSubmit={e => { e.preventDefault(); void send(); }}>
      <GlassField><textarea id="edit-instruction" aria-label="剪辑指令" value={instruction} onChange={event => setInstruction(event.target.value)}
        rows={2} maxLength={2000} placeholder={scoped ? '描述要如何修改当前选择…' : '描述你想要的剪辑…'} disabled={!editable}
        onKeyDown={event => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
            event.preventDefault();
            void send();
          }
        }}/></GlassField>
      <div className="storyboard-footer">
        <span title={collaboration?.issue}>{collaboration?.issue || (duration > 0 ? clock(duration, true) : '')}</span>
        {output ? <><button type="button" className="storyboard-button cl-control" onClick={onPreview}>播放成片</button>
          <a className="storyboard-button cl-control cl-secondary" href={output.url} download={output.filename}><ArrowDownToLine size={14}/>下载</a></>
          : duration > 0 && <button type="button" className="storyboard-button cl-control cl-secondary" disabled={!canExport} onClick={onExport}>确认导出</button>}
        <button type="submit" className="storyboard-button cl-control cl-primary" aria-busy={submitting || collaboration?.running || undefined}
          disabled={!canSend || !instruction.trim()}>{submitting || collaboration?.running ? <LoaderCircle size={14} className="spin"/> : <Send size={14}/>}发送</button>
      </div>
    </form>
  </section>;
}
