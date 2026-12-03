import { useEffect, useLayoutEffect, useRef } from 'react';
import type { KeyboardEvent, ReactNode } from 'react';
import { createPortal } from 'react-dom';

export type MenuAction = { label: string; icon: ReactNode; run: () => void; danger?: boolean; unavailable?: string };
export type MenuAnchor = { x: number; y: number; anchor: HTMLElement };

export function menuAnchor(anchor: HTMLElement, x?: number, y?: number): MenuAnchor {
  const box = anchor.getBoundingClientRect();
  return { anchor, x: x ?? box.left, y: y ?? box.bottom + 4 };
}

export function opensMenu(event: KeyboardEvent) {
  return event.key === 'ContextMenu' || (event.shiftKey && event.key === 'F10');
}

export default function ContextMenu({ x, y, actions, onClose, id = 'asset-action-menu', label = '素材操作' }: {
  x: number; y: number; actions: MenuAction[]; onClose: (restoreFocus: boolean) => void; id?: string; label?: string;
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
  }, [x, y, actions.length]);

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
    event.stopPropagation();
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

  return createPortal(<div ref={menu} id={id} className="asset-action-menu" role="menu" aria-label={label} onKeyDown={navigate}>
    {actions.map(action => <button key={action.label} type="button" role="menuitem" className={action.danger ? 'danger' : undefined}
      aria-disabled={Boolean(action.unavailable)} tabIndex={-1} onClick={() => {
        if (action.unavailable) return;
        onClose(true);
        action.run();
      }}>{action.icon}<span>{action.label}{action.unavailable && <small>{action.unavailable}</small>}</span></button>)}
  </div>, document.body);
}
