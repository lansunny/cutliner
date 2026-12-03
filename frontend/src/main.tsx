import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import WorkbenchBoundary from './WorkbenchBoundary';
import './style.css';
import './flow-theme.css';
import './agent-workspace.css';
import './editor-layout.css';
import './project-home.css';
import './workbench-ui.css';

ReactDOM.createRoot(document.getElementById('root')!).render(<React.StrictMode><WorkbenchBoundary><App /></WorkbenchBoundary></React.StrictMode>);
