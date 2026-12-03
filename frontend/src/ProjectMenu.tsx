import { useEffect, useRef, useState } from 'react';
import { ChevronDown, X } from 'lucide-react';
import type { EditProject, ProjectMemory, ProjectSummary } from './edit-project';
import ProjectWiki from './ProjectWiki';

type Props = {
  project: EditProject;
  request: <T>(url: string, body?: unknown) => Promise<T>;
  onSwitch: (id: string) => Promise<unknown>;
  onCreate: (name: string, goal: string) => Promise<unknown>;
  onBrief: (name: string, goal: string) => Promise<unknown>;
  report: (error: string) => void;
  archiveJump?: string[];
  onArchiveOpened?: () => void;
};

export default function ProjectMenu({ project, request, onSwitch, onCreate, onBrief, report, archiveJump, onArchiveOpened }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);
  const [screen, setScreen] = useState<'projects' | 'new' | 'brief' | 'memory' | 'wiki'>('projects');
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [items, setItems] = useState<ProjectMemory[]>([]);
  const [query, setQuery] = useState('');
  const [next, setNext] = useState<number | null>(null);
  const [selected, setSelected] = useState<ProjectMemory>();
  const [memoryEditing, setMemoryEditing] = useState(false);
  const [wikiTargets, setWikiTargets] = useState<string[]>();
  const [name, setName] = useState('');
  const [goal, setGoal] = useState('');
  const [busy, setBusy] = useState(false);
  const [reload, setReload] = useState(0);
  const base = `/api/edit-projects/${project.id}`;

  function close() { dialog.current?.close(); }
  useEffect(() => {
    if (!archiveJump?.length || !dialog.current) return;
    setWikiTargets(archiveJump);
    setScreen('wiki');
    setOpen(true);
    if (!dialog.current.open) dialog.current.showModal();
    onArchiveOpened?.();
  }, [archiveJump, onArchiveOpened]);

  async function run(op: () => Promise<unknown>, leave = true) {
    setBusy(true);
    try { await op(); if (leave) close(); }
    catch (e) { report((e as Error).message); }
    finally { setBusy(false); }
  }
  function edit(mode: 'new' | 'brief') {
    setName(mode === 'brief' ? project.name : '');
    setGoal(mode === 'brief' ? project.goal : '');
    setScreen(mode);
  }

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    const failed = (e: Error) => { if (!cancelled) report(e.message); };
    if (screen === 'projects') {
      void request<{ projects: ProjectSummary[] }>(`/api/edit-projects?media_id=${encodeURIComponent(project.media_id)}`)
        .then(data => { if (!cancelled) setProjects(data.projects); }).catch(failed);
    } else if (screen === 'memory') {
      const timer = window.setTimeout(() => {
        void request<{ items: ProjectMemory[]; next_offset: number | null }>(`${base}/memory?q=${encodeURIComponent(query)}`)
          .then(data => { if (!cancelled) { setItems(data.items); setNext(data.next_offset); } }).catch(failed);
      }, 180);
      return () => { cancelled = true; clearTimeout(timer); };
    }
    return () => { cancelled = true; };
    // Requests are scoped to this project and screen.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, screen, project.id, project.context_revision, query, reload]);

  return <>
    <button type="button" className="project-trigger cl-control cl-secondary" aria-label="切换剪辑项目" aria-haspopup="dialog" title={project.goal || project.name}
      onClick={() => { setScreen('projects'); setOpen(true); dialog.current?.showModal(); }}>
      <span>{project.name}</span><ChevronDown size={14}/>
    </button>
    <dialog ref={dialog} className="project-dialog" aria-labelledby="project-dialog-title"
      onClose={() => { setOpen(false); setSelected(undefined); setMemoryEditing(false); setWikiTargets(undefined); }}
      onClick={event => { if (event.target === event.currentTarget) close(); }}>
      <div className="dialog-head"><h2 id="project-dialog-title">{{ projects: '剪辑项目', new: '新建项目', brief: '项目目标', memory: '已保存偏好', wiki: '项目 Wiki' }[screen]}</h2>
        <button type="button" className="icon-button cl-control cl-icon" aria-label="关闭项目窗口" title="关闭项目窗口" onClick={close}><X size={18}/></button>
      </div>
      {screen === 'projects' ? <>
        <div className="project-list">{projects.map(item => <button key={item.id} type="button" className="project-row lg"
          disabled={busy} aria-current={item.id === project.id} onClick={() => void run(() => onSwitch(item.id))}>
          <strong>{item.name}</strong>{item.goal && <small>{item.goal}</small>}
        </button>)}</div>
        <div className="project-buttons">
          <button type="button" className="lg" onClick={() => edit('brief')}>项目目标</button>
          <button type="button" className="lg" onClick={() => { setQuery(''); setScreen('memory'); }}>已保存偏好</button>
          <button type="button" className="lg" onClick={() => { setWikiTargets(undefined); setScreen('wiki'); }}>项目 Wiki</button>
          <button type="button" className="cl-control cl-primary" onClick={() => edit('new')}>新建项目</button>
        </div>
      </> : screen === 'wiki' ? open && <ProjectWiki key={project.id} base={base} initialArchives={wikiTargets} request={request}/> : screen === 'memory' ? <>
        <div className="project-memory-actions">
          <label className="field-label">搜索记忆<input maxLength={200} value={query} onChange={e => setQuery(e.target.value)}/></label>
          <button type="button" className="lg" disabled={busy} onClick={() => {
            setSelected(undefined); setName(''); setGoal(''); setMemoryEditing(true);
          }}>新增偏好</button>
        </div>
        <div className="project-list">{items.map(row => <button type="button" className="project-row lg" key={row.id}
          disabled={busy} onClick={() => { setSelected(row); setName(row.label); setGoal(row.value); setMemoryEditing(true); }}>
          <strong>{row.label}</strong><small>{row.value}</small>
        </button>)}</div>
        {next !== null && <button type="button" className="lg" disabled={busy} onClick={() => void run(async () => {
          const more = await request<{ items: ProjectMemory[]; next_offset: number | null }>(
            `${base}/memory?offset=${next}&q=${encodeURIComponent(query)}`);
          setItems(old => [...old, ...more.items]); setNext(more.next_offset);
        }, false)}>更多记忆</button>}
        {memoryEditing && <form onSubmit={e => {
          e.preventDefault();
          void run(async () => {
            await request(`${base}/memory`, { op: 'save', ...(selected ? { id: selected.id } : { kind: 'preference' }),
              label: name.trim(), value: goal.trim() });
            setSelected(undefined); setMemoryEditing(false); setReload(n => n + 1);
          }, false);
        }}>
          <label className="field-label">名称<input maxLength={40} required value={name} onChange={e => setName(e.target.value)}/></label>
          <label className="field-label">内容<textarea aria-label="偏好内容" maxLength={500} required
            value={goal} onChange={e => setGoal(e.target.value)}/></label>
          <div className="project-buttons">
            <button type="button" className="lg" disabled={busy} onClick={() => setMemoryEditing(false)}>取消</button>
            {selected && <button type="button" className="lg" disabled={busy} onClick={() => void run(async () => {
              await request(`${base}/memory`, { op: 'forget', id: selected.id });
              setSelected(undefined); setMemoryEditing(false); setReload(n => n + 1);
            }, false)}>遗忘</button>}
            <button type="submit" className="lg primary" disabled={busy || !name.trim() || !goal.trim()}>
              {selected ? '保存更正' : '保存偏好'}</button>
          </div>
        </form>}
      </> : <form onSubmit={e => {
        e.preventDefault(); void run(() => screen === 'new' ? onCreate(name, goal) : onBrief(name, goal));
      }}>
        <label className="field-label">项目名称<input required maxLength={80} value={name} onChange={e => setName(e.target.value)}/></label>
        <label className="field-label">剪辑目标<textarea maxLength={500} value={goal} onChange={e => setGoal(e.target.value)}/></label>
        <div className="project-buttons"><button type="button" className="cl-control cl-secondary" onClick={() => setScreen('projects')}>返回</button>
          <button type="submit" className="cl-control cl-primary" aria-busy={busy} disabled={busy || !name.trim()}>{screen === 'new' ? '创建' : '保存'}</button></div>
      </form>}
    </dialog>
  </>;
}
