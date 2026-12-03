import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Clapperboard, Film, FolderOpen, LoaderCircle, Plus, Upload, WifiOff, X } from 'lucide-react';
import HomeCamera from './HomeCamera';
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

export default function ProjectHome({ active, token, offline, media, collaborative,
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
      <div className="home-container home-navigation">
        <span className="wordmark">cutliner<span className="wordmark-dot"/></span>
        <nav aria-label="项目操作">
          <a className="home-action cl-control cl-quiet" href="#home-projects-title"><FolderOpen aria-hidden="true"/>最近项目</a>
          <button className="home-action cl-control cl-secondary" type="button" onClick={onImport}><Upload aria-hidden="true"/>导入素材</button>
          <button className="home-action cl-control cl-primary" type="button" onClick={newProject}><Plus aria-hidden="true"/>新建项目</button>
        </nav>
      </div>
    </header>
    <main id="project-home" className="home-main" aria-label="项目首页">
      <section className="home-intro home-camera-hero" aria-label="开始剪辑">
        <div className="home-brand">
          <p className="home-eyebrow">原片到成片</p>
          <h1>CUTLINER</h1>
        </div>
        <HomeCamera active={active}/>
        <div className="home-intro-description">
          <h2>智能剪辑工作室</h2>
          <p>检索 · 编排 · 剪辑</p>
          {resume && usable && <button className="home-hero-resume" aria-label="继续上次编辑" type="button" onClick={() => onOpen(resume)}>
            <Cover media={media.find(item => item.id === resume.media_id)}/>
            <span><strong>{resume.name}</strong><small>继续编辑</small></span>
            <ArrowRight size={16} aria-hidden="true"/>
          </button>}
        </div>
      </section>
      {(offline || catalog === 'error') && <div className="home-status" role="alert">
        <WifiOff size={18}/><span>{offline ? '本地服务未连接' : error || '暂时无法读取项目'}</span>
        <button type="button" className="lg" onClick={() => { onRetry(); setReload(n => n+1); }}>重试</button>
      </div>}
      {!offline && (!token || catalog === 'loading') && <p className="home-status" role="status"><LoaderCircle className="spin" size={17}/>正在读取项目</p>}
      <section className="home-recent" aria-labelledby="home-projects-title">
        <h2 id="home-projects-title">最近项目</h2>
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
