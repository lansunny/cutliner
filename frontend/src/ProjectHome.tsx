import { useEffect, useId, useRef, useState } from 'react';
import { ArrowRight, Clapperboard, Film, FolderOpen, LoaderCircle, Plus, Upload, WifiOff, X } from 'lucide-react';
import type { ProjectSummary } from './edit-project';
import type { Media } from './studio-types';
import { readLastProject } from './studio-location';

type Props = {
  active: boolean; animate: boolean; token?: string; offline: boolean;
  media: Media[]; collaborative: boolean;
  request: <T>(url: string, body?: unknown) => Promise<T>;
  onOpen: (summary: ProjectSummary) => void;
  onCreate: (mediaId: string, name: string, goal: string) => Promise<void>;
  onImport: () => void; onRetry: () => void; onEditor: () => void;
};

const updatedDate = new Intl.DateTimeFormat('zh-CN', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });

function coverUrl(media?: Media) {
  if (!media?.poster) return;
  try {
    const cover = new URL(media.poster, location.origin);
    if (cover.origin === location.origin && cover.pathname === `/api/thumb/${encodeURIComponent(media.id)}`) return cover.href;
  } catch { /* Unavailable or invalid local thumbnail. */ }
}

function Cover({ media }: { media?: Media }) {
  const poster = coverUrl(media);
  const [failed, setFailed] = useState('');
  return <div className="home-cover" aria-hidden="true">
    {poster && failed !== poster ? <img src={poster} alt="" loading="lazy" onError={() => setFailed(poster)}/>
      : <Film size={25} strokeWidth={1.35}/>}
  </div>;
}

function Hello({ animate }: { animate: boolean }) {
  const id = useId();
  return <svg className={`home-hello${animate ? ' hello-draw' : ''}`} viewBox="0 0 318 130" fill="none" role="img" aria-label="Hello">
    <defs>
      <linearGradient id={`${id}-ink`} gradientUnits="userSpaceOnUse" x1="11" y1="73" x2="344" y2="48" spreadMethod="repeat">
        <stop offset="0" stopColor="#b55255"/><stop offset=".16" stopColor="#c36d42"/>
        <stop offset=".33" stopColor="#ab801e"/><stop offset=".51" stopColor="#358475"/>
        <stop offset=".69" stopColor="#417db1"/><stop offset=".87" stopColor="#7860a4"/>
        <stop offset="1" stopColor="#b55255"/>
      </linearGradient>
      <mask id={`${id}-stroke`} maskUnits="userSpaceOnUse" x="0" y="0" width="318" height="130">
        <path className="hello-stroke" pathLength="1" d="M11 105 C28 104 44 76 56 42 C67 12 56 5 47 20 C33 42 23 81 20 113 C29 95 45 80 64 79 L81 77 C88 52 97 25 107 18 C119 9 109 39 100 56 C91 74 79 100 83 109 C87 120 104 101 116 96 C131 96 143 83 134 76 C123 68 112 86 116 101 C122 119 139 112 150 100 C165 82 183 49 185 29 C187 15 179 14 173 25 C163 43 150 75 151 96 C152 115 170 113 186 97 C203 79 217 46 218 27 C219 14 211 14 205 25 C195 44 184 77 185 97 C185 115 202 114 215 100 C226 87 234 74 247 76 C262 75 263 95 252 108 C243 118 226 113 226 99 C225 87 235 73 244 79 C251 85 250 93 264 91 C281 89 296 79 306 70"/>
      </mask>
    </defs>
    <g mask={`url(#${id}-stroke)`}>
      <rect className="hello-spectrum" x="0" width="470" height="130" fill={`url(#${id}-ink)`}/>
    </g>
  </svg>;
}

function ProjectTile({ project, origin, usable, continuing, onOpen }: {
  project: ProjectSummary; origin?: Media; usable: boolean; continuing?: boolean;
  onOpen: (project: ProjectSummary) => void;
}) {
  return <button className="home-project" type="button" disabled={!usable}
    onClick={() => onOpen(project)}>
    <Cover media={origin}/>
    <span className="home-project-text">
      <strong title={project.name}>{project.name}</strong>
      <span className="home-project-meta">
        {project.updated_at && Number.isFinite(project.updated_at) && <time dateTime={new Date(project.updated_at*1000).toISOString()}>
          {updatedDate.format(project.updated_at*1000)}</time>}
        {continuing && <span className="home-continue">继续编辑<ArrowRight size={14} aria-hidden="true"/></span>}
      </span>
    </span>
  </button>;
}

export default function ProjectHome({ active, animate, token, offline, media, collaborative,
  request, onOpen, onCreate, onImport, onRetry, onEditor }: Props) {
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [catalog, setCatalog] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [reload, setReload] = useState(0);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const [source, setSource] = useState('');
  const [name, setName] = useState('');
  const [goal, setGoal] = useState('');
  const [formError, setFormError] = useState('');
  const form = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    if (!active || offline || !token || !collaborative) return;
    let current = true;
    setCatalog('loading'); setError('');
    void request<{ projects: ProjectSummary[] }>('/api/edit-projects').then(value => {
      if (!current) return;
      setProjects([...value.projects].sort((a,b) => (b.updated_at ?? 0) - (a.updated_at ?? 0) || a.id.localeCompare(b.id)));
      setCatalog('ready');
    }).catch(error => {
      if (!current) return;
      setError(error instanceof Error ? error.message : '无法读取项目'); setCatalog('error');
    });
    return () => { current = false; };
  }, [active, offline, token, collaborative, request, reload]);

  const sources = media.filter(m => !m.library_hidden);
  const last = readLastProject();
  const resume = projects.find(p => p.id === last?.projectId && p.media_id === last.mediaId) ?? projects[0];
  const recent = resume ? [resume, ...projects.filter(p => p.id !== resume.id)] : projects;
  const usable = Boolean(token && !offline);
  function newProject() {
    setName(''); setGoal(''); setFormError('');
    setSource(sources.find(m => m.id === last?.mediaId)?.id ?? sources[0]?.id ?? '');
    form.current?.showModal();
  }

  return <div className="project-home" hidden={!active}>
    <header className="topbar home-topbar">
      <div className="home-container"><span className="wordmark">cutliner<span className="wordmark-dot"/></span></div>
    </header>
    <main id="project-home" className="home-main" aria-label="项目首页">
      <section className="home-intro" aria-label="开始剪辑">
        <p className="home-eyebrow">原片到成片</p>
        <Hello animate={animate}/>
        <div className="home-actions">
          <button className="home-action cl-control cl-primary" type="button" onClick={newProject}><Plus aria-hidden="true"/>新建项目</button>
          <button className="home-action cl-control cl-secondary" type="button" onClick={onImport}><Upload aria-hidden="true"/>导入素材</button>
        </div>
      </section>
      {(offline || catalog === 'error') && <div className="home-status" role="alert">
        <WifiOff size={18}/><span>{offline ? '本地服务未连接' : error || '暂时无法读取项目'}</span>
        <button type="button" className="lg" onClick={() => { onRetry(); setReload(n => n+1); }}>重试</button>
      </div>}
      {!offline && (!token || catalog === 'loading') && <p className="home-status" role="status"><LoaderCircle className="spin" size={17}/>正在读取项目</p>}
      <section className="home-recent" aria-labelledby="home-projects-title">
        <h1 id="home-projects-title">最近项目</h1>
        {recent.length > 0 ? <div className="home-project-grid">{recent.map(project =>
          <ProjectTile key={project.id} project={project} origin={media.find(item => item.id === project.media_id)}
            usable={usable} continuing={project.id === resume?.id} onOpen={onOpen}/>)}</div>
          : catalog === 'ready' || token && !collaborative ? <div className="home-empty"><FolderOpen size={22}/>
          {collaborative ? <div><strong>还没有项目</strong><p>新建项目，或导入一段素材开始。</p></div>
            : <><p>当前环境未启用项目管理</p><button className="home-action" type="button" onClick={onEditor}>打开工作台</button></>}
        </div> : null}
      </section>
    </main>
    <dialog ref={form} className="home-create-dialog workbench-dialog" aria-labelledby="home-create-heading" onCancel={e => { if (saving) e.preventDefault(); }}>
      <div className="dialog-head"><h2 id="home-create-heading">新建项目</h2>
        <button type="button" className="icon-button cl-control cl-icon" aria-label="关闭新建项目" title="关闭新建项目"
          disabled={saving} onClick={() => form.current?.close()}><X aria-hidden="true"/></button></div>
      {!usable || !collaborative || !sources.length ? <div className="home-create-empty">
        <p>{!usable ? '连接本地服务后即可新建项目。' : !collaborative ? '当前环境未启用项目管理。' : '先导入一段原片。'}</p>
        {usable && collaborative && <button type="button" className="cl-control cl-primary" onClick={() => { form.current?.close(); onImport(); }}><Upload aria-hidden="true"/>导入素材</button>}
      </div> : <form onSubmit={async event => {
        event.preventDefault(); if (!source || !name.trim() || saving) return;
        setSaving(true); setFormError('');
        try { await onCreate(source, name.trim(), goal.trim()); form.current?.close(); }
        catch (error) { setFormError(error instanceof Error ? error.message : '创建项目失败'); }
        finally { setSaving(false); }
      }}>
        <label className="field-label">原片素材<select value={source} required onChange={e => setSource(e.target.value)}>
          {sources.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></label>
        <label className="field-label">项目名称<input autoFocus required maxLength={80} value={name} onChange={e => setName(e.target.value)}/></label>
        <label className="field-label">剪辑目标<textarea maxLength={500} value={goal} onChange={e => setGoal(e.target.value)}/></label>
        {formError && <p role="alert">{formError}</p>}
        <button className="cl-control cl-primary" type="submit" disabled={!source || !name.trim() || saving}
          aria-busy={saving}><Clapperboard aria-hidden="true"/>{saving ? '正在创建…' : '创建项目'}</button>
      </form>}
    </dialog>
  </div>;
}
