import { useEffect, useLayoutEffect, useRef } from 'react';
import type { KeyboardEvent, ReactNode } from 'react';

export type AssetAction = { label: string; icon: ReactNode; run: () => void; danger?: boolean };

export default function AssetMenu({ x, y, actions, onClose }: {
  x: number; y: number; actions: AssetAction[]; onClose: (restoreFocus: boolean) => void;
}) {
  const menu = useRef<HTMLDivElement>(null);
  const close = useRef(onClose);
  close.current = onClose;

  useLayoutEffect(() => {
    if (!menu.current) return;
    const { width, height } = menu.current.getBoundingClientRect();
    menu.current.style.left = `${Math.max(8, Math.min(x, window.innerWidth - width - 8))}px`;
    menu.current.style.top = `${Math.max(8, Math.min(y, window.innerHeight - height - 8))}px`;
    menu.current.querySelector<HTMLElement>('[role=menuitem]')?.focus({ preventScroll: true });
  }, [x, y]);

  useEffect(() => {
    const outside = (event: PointerEvent) => {
      if (!menu.current?.contains(event.target as Node)) close.current(false);
    };
    const dismiss = () => close.current(false);
    document.addEventListener('pointerdown', outside, true);
    window.addEventListener('blur', dismiss);
    window.addEventListener('resize', dismiss);
    return () => {
      document.removeEventListener('pointerdown', outside, true);
      window.removeEventListener('blur', dismiss);
      window.removeEventListener('resize', dismiss);
    };
  }, []);

  function navigate(event: KeyboardEvent) {
    if (event.key === 'Escape' || event.key === 'Tab') {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); }
      onClose(true);
      return;
    }
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault(); event.stopPropagation();
    const buttons = [...(menu.current?.querySelectorAll<HTMLElement>('[role=menuitem]') ?? [])];
    const index = buttons.indexOf(document.activeElement as HTMLElement);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1 :
      (index + (event.key === 'ArrowDown' ? 1 : -1) + buttons.length) % buttons.length;
    buttons[next]?.focus();
  }

  return <div ref={menu} id="asset-action-menu" className="asset-action-menu" role="menu" aria-label="素材操作" onKeyDown={navigate}>
    {actions.map(action => <button key={action.label} type="button" role="menuitem" className={action.danger ? 'danger' : undefined}
      tabIndex={-1} onClick={() => { onClose(true); action.run(); }}>{action.icon}{action.label}</button>)}
  </div>;
}
