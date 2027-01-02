import { AppShell } from './components/AppShell';
import { AuthGate } from './components/AuthGate';
import {
  matchFleetMetricRoute,
  matchNodeRoute,
  ROUTES,
  RouterProvider,
  useLocation,
} from './lib/router';
import { ThemeProvider } from './lib/theme';
import { ClusterProvider, useClusterData } from './lib/useClusterData';
import { ActivityPage } from './pages/ActivityPage';
import { ComparePage } from './pages/ComparePage';
import { EfficiencyPage } from './pages/EfficiencyPage';
import { EnergyPage } from './pages/EnergyPage';
import { EnginesPage } from './pages/EnginesPage';
import { FleetManagePage } from './pages/FleetManagePage';
import { FleetMetricPage } from './pages/FleetMetricPage';
import { KioskPage } from './pages/KioskPage';
import { MissionsPage } from './pages/MissionsPage';
import { NodeDetailPage } from './pages/NodeDetailPage';
import { OverviewPage } from './pages/OverviewPage';
import { StoragePage } from './pages/StoragePage';
import { TokensPage } from './pages/TokensPage';
import { TopologyPage } from './pages/TopologyPage';

function PageSwitch() {
  const pathname = useLocation();
  const nodeId = matchNodeRoute(pathname);

  if (nodeId) {
    return <NodeDetailPage key={nodeId} nodeId={nodeId} />;
  }

  if (pathname === ROUTES.fleetManage || pathname === ROUTES.nodes) {
    return <FleetManagePage />;
  }

  const fleetMatch = matchFleetMetricRoute(pathname);
  if (fleetMatch) {
    return (
      <FleetMetricPage
        metric={fleetMatch.metric}
        redirectCanonical={!fleetMatch.valid}
      />
    );
  }

  switch (pathname) {
    case ROUTES.engines:
      return <EnginesPage />;
    case ROUTES.tokens:
      return <TokensPage />;
    case ROUTES.efficiency:
      return <EfficiencyPage />;
    case ROUTES.energy:
      return <EnergyPage />;
    case ROUTES.storage:
      return <StoragePage />;
    case ROUTES.compare:
      return <ComparePage />;
    case ROUTES.missions:
      return <MissionsPage />;
    case ROUTES.topology:
      return <TopologyPage />;
    case ROUTES.activity:
      return <ActivityPage />;
    case ROUTES.kiosk:
      return <KioskPage />;
    default:
      return <OverviewPage />;
  }
}

function AuthenticatedApp() {
  const { authLoading, authRequired } = useClusterData();

  if (authLoading) {
    return (
      <div
        className="flex min-h-screen items-center justify-center"
        style={{ backgroundColor: 'var(--bg-base)' }}
      >
        <div
          className="h-6 w-6 animate-spin rounded-full border-2 border-t-transparent"
          style={{ borderColor: 'var(--accent)', borderTopColor: 'transparent' }}
          aria-label="Checking session"
        />
      </div>
    );
  }

  if (authRequired) {
    return <AuthGate />;
  }

  return (
    <AppShell>
      <PageSwitch />
    </AppShell>
  );
}

export function App() {
  return (
    <ThemeProvider>
      <RouterProvider>
        <ClusterProvider>
          <AuthenticatedApp />
        </ClusterProvider>
      </RouterProvider>
    </ThemeProvider>
  );
}

export default App;
