export type StudioLocation = { view: 'home' | 'editor'; mediaId?: string; projectId?: string };

export function readStudioLocation(): StudioLocation {
  const params = new URLSearchParams(window.location.search);
  const projectId = params.get('project') || params.get('project_id') || undefined;
  const mediaId = params.get('media') || params.get('media_id') || undefined;
  return { view: projectId || mediaId || location.hash === '#workspace' ? 'editor' : 'home', projectId, mediaId };
}

export function studioLocationKey(target: StudioLocation) {
  return JSON.stringify([target.view, target.mediaId ?? '', target.projectId ?? '']);
}

export function writeStudioLocation(target: StudioLocation, replace = false) {
  const url = new URL(location.href);
  for (const key of ['project', 'project_id', 'media', 'media_id']) url.searchParams.delete(key);
  if (target.projectId) url.searchParams.set('project', target.projectId);
  if (target.mediaId) url.searchParams.set('media', target.mediaId);
  url.hash = target.view === 'editor' ? 'workspace' : '';
  if (url.href !== location.href) {
    if (replace) history.replaceState(null, '', url);
    else history.pushState(null, '', url);
  }
}

const lastKey = 'cutliner.recent-project.v1';
export function readLastProject(): { projectId: string; mediaId: string } | undefined {
  try {
    const last = JSON.parse(localStorage.getItem(lastKey) ?? 'null');
    if (typeof last?.projectId === 'string' && typeof last?.mediaId === 'string') return last;
  } catch { /* A storage failure must not block the catalog. */ }
}
export function rememberProject(projectId: string, mediaId: string) {
  try { localStorage.setItem(lastKey, JSON.stringify({ projectId, mediaId })); }
  catch { /* Recency on this device is optional. */ }
}
