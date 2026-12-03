import { useEffect, useRef, useState } from 'react';

type Drawer = 'library' | 'chat';
const narrowQuery = '(max-width: 879px)';
const preferenceKey = 'cutliner.workbench.library.v1';
export const dockId = { library: 'library-panel', chat: 'editing-workbench' } as const;

export function useWorkbenchDocks() {
  const [compact, setCompact] = useState(() => matchMedia(narrowQuery).matches);
  const [collapsed, setCollapsed] = useState(() => {
    try { return localStorage.getItem(preferenceKey) !== 'expanded'; }
    catch { return true; }
  });
  const [drawer, setDrawer] = useState<Drawer | null>(null);
  const origin = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const query = matchMedia(narrowQuery);
    const update = () => { setCompact(query.matches); setDrawer(null); };
    query.addEventListener('change', update);
    update();
    return () => query.removeEventListener('change', update);
  }, []);

  function setDesktopCollapsed(value: boolean) {
    setCollapsed(value);
    try { localStorage.setItem(preferenceKey, value ? 'collapsed' : 'expanded'); }
    catch { /* The current view still works when storage is unavailable. */ }
  }

  function close() {
    const trigger = origin.current;
    setDrawer(null);
    requestAnimationFrame(() => {
      if (trigger?.isConnected && trigger.getClientRects().length) trigger.focus({ preventScroll: true });
    });
  }

  function open(next: Drawer, trigger?: HTMLElement) {
    if (drawer === next) { close(); return; }
    origin.current = trigger ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null);
    setDrawer(next);
  }

  useEffect(() => {
    if (!compact || !drawer) return;
    const panel = document.getElementById(dockId[drawer]);
    if (!panel) return;
    const focusable = () => Array.from(panel.querySelectorAll<HTMLElement>(
      'button:not(:disabled), a[href], input:not(:disabled), textarea:not(:disabled), select:not(:disabled), summary, [tabindex]',
    )).filter(el => el.tabIndex >= 0 && el.getClientRects().length && !el.closest('[inert]'));
    const frame = requestAnimationFrame(() => panel.querySelector<HTMLElement>('[data-dock-close]')?.focus());
    const keydown = (event: KeyboardEvent) => {
      if (document.querySelector('dialog[open]') || event.defaultPrevented) return;
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close(); }
      if (event.key !== 'Tab') return;
      const items = focusable();
      const first = items[0], last = items.at(-1);
      if (!first || !last) { event.preventDefault(); return; }
      const focused = document.activeElement;
      if (!panel.contains(focused) || (event.shiftKey ? focused === first : focused === last)) {
        event.preventDefault(); (event.shiftKey ? last : first).focus();
      }
    };
    document.addEventListener('keydown', keydown);
    return () => { cancelAnimationFrame(frame); document.removeEventListener('keydown', keydown); };
  }, [compact, drawer]);

  return { compact, collapsed, drawer, close, open, setDesktopCollapsed };
}
