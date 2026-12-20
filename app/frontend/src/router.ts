import { useEffect, useState } from "react";

// A tiny router for four pages; the backend serves index.html for every non-API path.
export type Route = "/" | "/history" | "/model" | "/about";
const ROUTES: Route[] = ["/", "/history", "/model", "/about"];

function current(): Route {
  const p = window.location.pathname.replace(/\/+$/, "") || "/";
  return (ROUTES as string[]).includes(p) ? (p as Route) : "/";
}

export function useRoute(): [Route, (to: Route) => void] {
  const [route, setRoute] = useState<Route>(current);
  useEffect(() => {
    const onPop = () => setRoute(current());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);
  const navigate = (to: Route) => {
    if (to !== route) window.history.pushState({}, "", to);
    setRoute(to);
    window.scrollTo({ top: 0 });
  };
  return [route, navigate];
}
