import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';

interface RouterContextValue {
  pathname: string;
  navigate: (to: string, opts?: { replace?: boolean }) => void;
}

const RouterContext = createContext<RouterContextValue>({
  pathname: '/',
  navigate: () => {},
});

function normalizePath(p: string): string {
  if (!p || p === '/') return '/';
  return p.endsWith('/') && p.length > 1 ? p.slice(0, -1) : p;
}

function buildTargetUrl(to: string): { pathname: string; url: string } {
  const hashIdx = to.indexOf('#');
  const hash = hashIdx >= 0 ? to.slice(hashIdx) : '';
  const beforeHash = hashIdx >= 0 ? to.slice(0, hashIdx) : to;
  const queryIdx = beforeHash.indexOf('?');
  const rawPath = queryIdx >= 0 ? beforeHash.slice(0, queryIdx) : beforeHash;
  const explicitSearch = queryIdx >= 0 ? beforeHash.slice(queryIdx) : '';
  const pathname = normalizePath(rawPath);

  if (explicitSearch) {
    return { pathname, url: `${pathname}${explicitSearch}${hash}` };
  }

  // Preserve active ?vendor=... query parameter across route navigations
  let preservedSearch = '';
  try {
    const currentParams = new URLSearchParams(window.location.search);
    const vendor = currentParams.get('vendor');
    if (vendor && vendor.trim().length > 0) {
      const nextParams = new URLSearchParams();
      nextParams.set('vendor', vendor.trim());
      preservedSearch = `?${nextParams.toString()}`;
    }
  } catch {
    // ignore URLSearchParams errors
  }

  return { pathname, url: `${pathname}${preservedSearch}${hash}` };
}

export function RouterProvider({ children }: { children: React.ReactNode }) {
  const [pathname, setPathname] = useState<string>(() => normalizePath(window.location.pathname));

  useEffect(() => {
    const onPopState = () => {
      setPathname(normalizePath(window.location.pathname));
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const navigate = useCallback((to: string, opts?: { replace?: boolean }) => {
    const { pathname: nextPathname, url } = buildTargetUrl(to);
    const currentUrl = `${normalizePath(window.location.pathname)}${window.location.search}${window.location.hash}`;
    if (url === currentUrl && nextPathname === normalizePath(window.location.pathname)) {
      return;
    }
    if (opts?.replace) {
      window.history.replaceState(null, '', url);
    } else {
      window.history.pushState(null, '', url);
    }
    setPathname(nextPathname);
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
  }, []);

  return (
    <RouterContext.Provider value={{ pathname, navigate }}>
      {children}
    </RouterContext.Provider>
  );
}

export function useLocation(): string {
  return useContext(RouterContext).pathname;
}

export function useNavigate() {
  return useContext(RouterContext).navigate;
}

export interface LinkProps extends React.AnchorHTMLAttributes<HTMLAnchorElement> {
  to: string;
  replace?: boolean;
}

export function Link({ to, replace, onClick, target, children, ...rest }: LinkProps) {
  const navigate = useNavigate();

  const handleClick = (e: React.MouseEvent<HTMLAnchorElement>) => {
    onClick?.(e);
    if (
      e.defaultPrevented ||
      e.button !== 0 ||
      e.metaKey ||
      e.altKey ||
      e.ctrlKey ||
      e.shiftKey ||
      (target && target !== '_self')
    ) {
      return;
    }
    e.preventDefault();
    navigate(to, { replace });
  };

  return (
    <a href={to} target={target} onClick={handleClick} {...rest}>
      {children}
    </a>
  );
}

export type FleetMetricKey = 'decode' | 'prefill' | 'power' | 'memory' | 'requests';

export const FLEET_METRICS: readonly FleetMetricKey[] = [
  'decode',
  'prefill',
  'power',
  'memory',
  'requests',
] as const;

export const ROUTES = {
  overview: '/',
  engines: '/engines',
  tokens: '/tokens',
  efficiency: '/efficiency',
  energy: '/energy',
  storage: '/storage',
  compare: '/compare',
  missions: '/missions',
  topology: '/topology',
  activity: '/activity',
  kiosk: '/kiosk',
  fleetManage: '/fleet/manage',
  nodes: '/nodes',
  fleetDecode: '/fleet/decode',
  fleetPrefill: '/fleet/prefill',
  fleetPower: '/fleet/power',
  fleetMemory: '/fleet/memory',
  fleetRequests: '/fleet/requests',
} as const;

export function matchNodeRoute(pathname: string): string | null {
  const m = pathname.match(/^\/node\/([^/]+)$/);
  if (!m) return null;
  try {
    return decodeURIComponent(m[1]);
  } catch {
    return m[1];
  }
}

export function matchFleetMetricRoute(
  pathname: string,
): { metric: FleetMetricKey; valid: boolean } | null {
  if (pathname === '/fleet') {
    return { metric: 'decode', valid: false };
  }
  const m = pathname.match(/^\/fleet\/([^/]+)$/);
  if (!m) return null;
  let raw = m[1];
  try {
    raw = decodeURIComponent(m[1]);
  } catch {
    // keep raw
  }
  const normalized = raw.toLowerCase();
  if (normalized === 'manage') {
    return null;
  }
  if ((FLEET_METRICS as readonly string[]).includes(normalized)) {
    return { metric: normalized as FleetMetricKey, valid: true };
  }
  return { metric: 'decode', valid: false };
}
