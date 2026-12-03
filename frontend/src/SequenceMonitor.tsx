import { useEffect, useRef, useState } from 'react';
import type { Media } from './studio-types';
import { mediaFailure } from './studio-response';

export default function SequenceMonitor({ media, sourceTime, playing, muted, fit, onToggle, onReady, onSourceTime, onSourceEnded, onUnavailable }: {
  media?: Media; sourceTime: number; playing: boolean; muted: boolean; fit: boolean; onToggle: () => void;
  onReady: (ready: boolean) => void;
  onSourceTime?: (seconds: number) => void;
  onSourceEnded?: () => void;
  onUnavailable?: (reason: string) => void;
}) {
  const player = useRef<HTMLVideoElement>(null);
  const [convert, setConvert] = useState(() => /\.(mkv|avi)$/i.test(media?.filename ?? ''));
  const [unsupported, setUnsupported] = useState('');
  const [still, setStill] = useState(sourceTime);
  const fitStyle = { objectFit: fit ? 'contain' as const : 'cover' as const };
  const at = Math.max(0, Math.min(sourceTime, (media?.duration ?? 0) - .03));
  const offset = convert ? Math.floor(at / 12) * 12 : 0;
  const src = !media ? undefined : convert ? `/api/preview/${media.id}?start=${offset}&end=${Math.min(media.duration, offset + 12)}` : media.url;
  const localTime = at - offset;
  const visible = Boolean(onUnavailable);
  const failure = useRef(onUnavailable);
  failure.current = onUnavailable;

  useEffect(() => {
    if (visible && unsupported) failure.current?.(unsupported);
  }, [visible, unsupported, playing]);

  const seek = (video: HTMLVideoElement) => {
    video.currentTime = Math.min(localTime, Math.max(0, video.duration - .03));
  };

  useEffect(() => {
    if (!unsupported) return;
    const timer = window.setTimeout(() => setStill(sourceTime), 140);
    return () => window.clearTimeout(timer);
  }, [sourceTime, unsupported]);

  useEffect(() => {
    const video = player.current;
    if (!video || video.readyState === 0) return;
    const drift = Math.abs(video.currentTime - localTime);
    if (drift > (playing ? .32 : .015)) seek(video);
  }, [playing, localTime]);

  useEffect(() => {
    const video = player.current;
    if (!video) return;
    if (!playing) video.pause();
    else void video.play().catch(() => {});
  }, [playing, src]);

  if (!media) return <div className="sequence-monitor-gap" aria-label="序列空白画面"/>;
  if (unsupported) return <img className="range-preview-poster" src={`/api/thumb/${media.id}?t=${still.toFixed(2)}`} alt={media.name} style={fitStyle}/>;
  return <video ref={player} key={src} src={src} muted={muted} playsInline preload="auto" style={fitStyle}
    onLoadStart={() => onReady(false)} onCanPlay={() => onReady(true)} onLoadedMetadata={event => {
      seek(event.currentTarget);
      if (playing) void event.currentTarget.play().catch(() => {});
  }} onTimeUpdate={event => { if (playing) onSourceTime?.(offset + event.currentTarget.currentTime); }}
  onEnded={() => {
    const boundary = offset + 12;
    if (convert && media.duration - boundary > .04) onSourceTime?.(boundary + .005);
    else onSourceEnded?.();
  }} onError={event => {
      if (!convert) { onReady(false); setConvert(true); }
      else { setStill(sourceTime); setUnsupported(mediaFailure(event.currentTarget)); onReady(false); }
    }} onClick={onToggle}/>;
}
