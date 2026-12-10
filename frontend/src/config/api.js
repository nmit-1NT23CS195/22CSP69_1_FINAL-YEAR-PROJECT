export const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8080"
).replace(/\/+$/, "");

export function getAuthToken() {
  try {
    return localStorage.getItem("placebuddy_token") || "";
  } catch {
    return "";
  }
}

export async function apiFetch(path, options = {}) {
  const url = path.startsWith("http")
    ? path
    : `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;

  const headers = new Headers(options.headers || {});
  const token = getAuthToken();
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  const res = await fetch(url, {
    ...options,
    headers,
  });

  const isAuthEndpoint =
    url.includes("/api/auth/login") ||
    url.includes("/api/auth/register") ||
    url.includes("/api/auth/demo");

  if (res.status === 401 && !isAuthEndpoint && typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("placebuddy:unauthorized"));
  }

  return res;
}
