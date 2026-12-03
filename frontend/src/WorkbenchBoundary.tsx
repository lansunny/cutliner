import { Component } from 'react';
import type { ErrorInfo, ReactNode } from 'react';

export default class WorkbenchBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() { return { failed: true }; }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Cutliner workbench rendering failed', error, info.componentStack);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return <main className="workbench-recovery" role="alert">
      <div>
        <strong>cutliner.</strong>
        <h1>工作台加载中断</h1>
        <p>已保存的工程仍在本地。重新加载工作台后，可从最近一次保存继续。</p>
        <button className="primary" type="button" onClick={() => window.location.reload()}>重新加载工作台</button>
      </div>
    </main>;
  }
}
