import { EventType } from '@ag-ui/core';
import { CustomEventSchema, StateSnapshotEventSchema } from '@ag-ui/core/schemas';
import { createParser } from 'eventsource-parser';
import type { EditProject, ProjectEvent } from './edit-project';

export type EditTransport = 'connecting' | 'live' | 'polling';

const PROJECT_EVENT = 'cutliner.project.event';
const CONNECT_MS = 7_000;
const SILENCE_MS = 25_000;

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);
const isSequence = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;

function projectEvent(value: unknown, id: string): value is ProjectEvent {
  return isObject(value) && value.project_id === id && isSequence(value.seq) && isSequence(value.revision)
    && typeof value.type === 'string' && typeof value.message === 'string';
}

function projectState(value: unknown, id: string, mediaId: string): value is EditProject {
  return isObject(value) && value.id === id && value.media_id === mediaId &&
    isSequence(value.event_seq) && isSequence(value.revision) &&
    isObject(value.draft) && Array.isArray(value.draft.shots) &&
    isObject(value.checks) && isObject(value.work) && Array.isArray(value.issues);
}

export async function readProjectStream(
  id: string, mediaId: string, token: string, after: number, signal: AbortSignal,
  callbacks: { onState: (value: EditProject) => void; onEvent: (value: ProjectEvent) => void },
) {
  const connection = new AbortController();
  let watchdog = 0;
  let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
  const keepAlive = (timeout = SILENCE_MS) => {
    window.clearTimeout(watchdog);
    watchdog = window.setTimeout(() => connection.abort(), timeout);
  };
  keepAlive(CONNECT_MS);
  try {
    const response = await fetch(`/api/edit-projects/${id}/stream?after=${after}`, {
      signal: AbortSignal.any([signal, connection.signal]),
      headers: { Accept: 'text/event-stream', 'X-Studio-Token': token },
      cache: 'no-store',
    });
    if (!response.ok || !response.body || !response.headers.get('Content-Type')?.startsWith('text/event-stream')) {
      throw new Error('实时流暂不可用');
    }
    let cursor = after;
    const parser = createParser({
      maxBufferSize: 1_000_000,
      onError: error => { throw error; },
      onEvent: frame => {
        const input: unknown = JSON.parse(frame.data);
        if (!isObject(input)) throw new Error('AG-UI 事件无效');
        if (input.type === EventType.CUSTOM && input.name === PROJECT_EVENT) {
          const event = CustomEventSchema.parse(input);
          if (!projectEvent(event.value, id)) throw new Error('项目事件无效');
          if (event.value.seq <= cursor) return;
          if (event.value.seq !== cursor + 1) throw new Error('项目事件缺失');
          callbacks.onEvent(event.value);
          cursor = event.value.seq;
        } else if (input.type === EventType.STATE_SNAPSHOT) {
          const event = StateSnapshotEventSchema.parse(input);
          if (!projectState(event.snapshot, id, mediaId) || event.snapshot.event_seq !== cursor) {
            throw new Error('项目快照与事件序号不一致');
          }
          callbacks.onState(event.snapshot);
        }
      },
    });
    const decoder = new TextDecoder();
    reader = response.body.getReader();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      keepAlive(); // Heartbeats also reset the idle deadline.
      parser.feed(decoder.decode(value, { stream: true }));
    }
  } finally {
    window.clearTimeout(watchdog);
    connection.abort();
    reader?.releaseLock();
  }
}
