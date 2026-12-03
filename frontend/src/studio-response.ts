export class StudioResponseError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}

const statusHint = (status: number) => {
  if (status === 403) return '本地连接凭证已失效，请刷新页面后再操作。';
  if (status === 404) return '对应的素材、任务或项目已不存在，请刷新后重新选择。';
  if (status === 409) return '时间线或任务状态已变化，请查看最新状态后再操作。';
  if (status === 413) return '文件或请求太大。大视频请通过本地路径导入。';
  if (status === 503) return '本地服务暂时不可用，请检查 Cutliner 是否正常运行。';
  if (status >= 500) return '本地服务未能处理这次请求，请查看服务终端。';
  return `请求未完成（HTTP ${status}），请检查输入后再操作。`;
};

export async function readStudioJson<T>(response: Response): Promise<T> {
  let data: unknown;
  try { data = await response.json(); } catch { /* An error page is not an API response. */ }
  const body = typeof data === 'object' && data !== null ? data as { error?: unknown } : undefined;
  if (!response.ok) {
    const reason = typeof body?.error === 'string' ? body.error.trim() : '';
    throw new StudioResponseError(reason || statusHint(response.status), response.status);
  }
  if (!body || Array.isArray(body)) throw new StudioResponseError('本地服务返回的内容异常，请刷新工作台后检查操作结果。', response.status);
  return data as T;
}

export function connectionFailure(error: unknown, writing = false) {
  const timeout = error instanceof Error && ['TimeoutError', 'AbortError'].includes(error.name);
  return writing
    ? `${timeout ? '请求超时' : '本地连接中断'}，提交结果暂未确认。请先刷新状态，不要重复提交。`
    : `${timeout ? '读取本地服务超时' : '无法连接本地服务'}，请检查 Cutliner 是否正在运行。`;
}

export function mediaFailure(video: HTMLVideoElement) {
  switch (video.error?.code) {
    case 1: return '预览加载被中断，请重试。';
    case 2: return '未能读取预览数据。请检查本地服务和原片是否可访问，再重试。';
    case 3: return '预览解码失败。请重试；若仍失败，检查原片能否正常播放。';
    default: return '预览文件不可用。请检查原片和本地服务，或缩短选段后重试。';
  }
}
