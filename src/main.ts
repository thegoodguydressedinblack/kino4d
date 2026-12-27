import './ui/styles.css';
import { C4DApp } from './ui/app';

function boot() {
  const root = document.getElementById('app');
  if (root) {
    new C4DApp(root);
  }
}

if (document.readyState === 'loading') {
  window.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
