import {
  Activity, BarChart3, BookOpen, CircuitBoard, History, LayoutDashboard, Menu, ScanLine, Sparkles, X,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { button, Empty } from './components/ui'
import { api } from './lib/api'
import { useQuery } from './lib/use-query'
import { CopilotPage } from './pages/copilot'
import { DashboardPage } from './pages/dashboard'
import { HistoryPage } from './pages/history'
import { InspectionPage, NewInspectionPage } from './pages/inspection'
import { KnowledgePage } from './pages/knowledge'
import { ModelsPage } from './pages/models'

const navigation = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/new-inspection', label: 'New Inspection', icon: ScanLine },
  { to: '/inspections', label: 'Inspection History', icon: History },
  { to: '/copilot', label: 'AI Copilot', icon: Sparkles },
  { to: '/knowledge', label: 'Knowledge Base', icon: BookOpen },
  { to: '/models', label: 'Model Performance', icon: BarChart3 },
]

function ApiStatus() {
  const health = useQuery(api.health)
  const status = health.loading ? 'Connecting…' : health.error ? 'API unavailable' : 'API connected'
  return <span className="api-status" title={status}><span className={`status-dot ${health.data ? 'connected' : ''}`} />{status}</span>
}

export function App() {
  const [menuOpen, setMenuOpen] = useState(false)
  const { pathname } = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [pathname])
  const active = navigation.find((item) => item.to === pathname) ??
    (pathname.startsWith('/inspections/') ? navigation[2] : undefined)
  return <div className="app-shell">
    <a className="skip-link" href="#main-content">Skip to content</a>
    {menuOpen && <button className="drawer-backdrop" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}
    <aside className={`sidebar ${menuOpen ? 'sidebar-open' : ''}`} id="sidebar">
      <Link to="/" className="brand" onClick={() => setMenuOpen(false)}>
        <span className="brand-mark"><CircuitBoard size={23} strokeWidth={1.8} /></span>
        <span>Inspect<span className="brand-accent">AI</span><small>Inspection workspace</small></span>
      </Link>
      <span className="nav-title">Workspace</span>
      <nav aria-label="Main navigation">
        {navigation.map(({ label, to, icon: Icon }) =>
          <NavLink to={to} end={to === '/'} key={to} onClick={() => setMenuOpen(false)}>
            <Icon size={19} strokeWidth={1.75} /><span>{label}</span>
          </NavLink>)}
      </nav>
      <div className="sidebar-footer"><Activity size={17} /> Local workspace</div>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <div className="top-location">
          <button className="mobile-menu" aria-label={menuOpen ? 'Close menu' : 'Open menu'}
            aria-controls="sidebar" aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>
            {menuOpen ? <X size={22} /> : <Menu size={22} />}
          </button>
          <span className="top-workspace">Workspace</span><span className="crumb-divider">/</span><strong>{active?.label ?? 'Page'}</strong>
        </div>
        <ApiStatus />
      </header>
      <main id="main-content" className="main-content">
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/new-inspection" element={<NewInspectionPage />} />
          <Route path="/inspections" element={<HistoryPage />} />
          <Route path="/inspections/:id" element={<InspectionPage />} />
          <Route path="/copilot" element={<CopilotPage />} />
          <Route path="/knowledge" element={<KnowledgePage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="*" element={<Empty title="Page unavailable" action={<Link className={button()} to="/">Go to dashboard</Link>} />} />
        </Routes>
      </main>
    </div>
  </div>
}
