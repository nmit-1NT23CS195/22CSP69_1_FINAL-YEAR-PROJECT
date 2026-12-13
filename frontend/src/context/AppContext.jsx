import React, { createContext, useState, useContext, useCallback, useEffect } from 'react';
import { apiFetch } from '../config/api';

/**
 * AppContext — Global Auth & Student Profile State Vault
 * ─────────────────────────────────────────────────────────────────────────────
 * Hydrates signed auth session + profile from PostgreSQL (/api/auth/me) across
 * refreshes while keeping resume text, target role, and CGPA scoped cleanly.
 */

const AppContext = createContext(null);

function readStorage(key, fallback = '') {
  try {
    const val = localStorage.getItem(key);
    return val !== null ? val : fallback;
  } catch {
    return fallback;
  }
}

function getInitialUser() {
  try {
    const raw = readStorage('placebuddy_user', '');
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

const resumeTextKey = (uid) => `placebuddy_resume_text_${uid || 'default_user'}`;
const resumeNameKey = (uid) => `placebuddy_resume_name_${uid || 'default_user'}`;
const targetRoleKey = (uid) => `placebuddy_target_role_${uid || 'default_user'}`;
const cgpaKey = (uid) => `placebuddy_cgpa_${uid || 'default_user'}`;

function writeStorage(key, val) {
  try {
    if (val === null || val === undefined || val === '') {
      localStorage.removeItem(key);
    } else {
      localStorage.setItem(key, String(val));
    }
  } catch {}
}

export const AppProvider = ({ children }) => {
  const [token, setToken] = useState(() => readStorage('placebuddy_token', ''));
  const [user, setUser] = useState(() => getInitialUser());
  const [authLoading, setAuthLoading] = useState(() => Boolean(readStorage('placebuddy_token', '')));
  const [authWarning, setAuthWarning] = useState('');
  const [hasProfile, setHasProfile] = useState(() => {
    try {
      const parsedUser = getInitialUser();
      const uid = parsedUser?.user_id || '';
      if (!uid) return false;
      return (
        readStorage(`placebuddy_has_profile_${uid}`, '') === 'true' ||
        Boolean(readStorage(targetRoleKey(uid), ''))
      );
    } catch {
      return false;
    }
  });

  const [resumeFile, setResumeFileState] = useState(null);
  const [resumeFileName, setResumeFileNameState] = useState(() => {
    const parsedUser = getInitialUser();
    const uid = parsedUser?.user_id;
    return uid ? readStorage(resumeNameKey(uid), '') : '';
  });
  const [extractedResumeText, setExtractedResumeTextState] = useState(() => {
    const parsedUser = getInitialUser();
    const uid = parsedUser?.user_id;
    return uid ? readStorage(resumeTextKey(uid), '') : '';
  });
  const [initialTargetRole, setInitialTargetRole] = useState(() => {
    const parsedUser = getInitialUser();
    const uid = parsedUser?.user_id;
    return uid ? readStorage(targetRoleKey(uid), '') : '';
  });
  const [cgpa, setCgpaState] = useState(() => {
    const parsedUser = getInitialUser();
    const uid = parsedUser?.user_id;
    const saved = uid ? readStorage(cgpaKey(uid), '') : '';
    if (saved !== '') {
      const parsed = parseFloat(saved);
      return Number.isFinite(parsed) ? parsed : null;
    }
    return null;
  });
  const [isOnboarded, setIsOnboarded] = useState(() => {
    const parsedUser = getInitialUser();
    const uid = parsedUser?.user_id;
    return uid ? Boolean(readStorage(targetRoleKey(uid), '')) : false;
  });

  const isAuthenticated = Boolean(token && user?.user_id);
  const userId = user?.user_id || 'default_user';

  const setResumeFileName = useCallback((name) => {
    const clean = name ? String(name) : '';
    const activeUid = user?.user_id || readStorage('placebuddy_user_id', 'default_user');
    setResumeFileNameState(clean);
    writeStorage(resumeNameKey(activeUid), clean);
  }, [user]);

  const setResumeText = useCallback((text) => {
    const clean = text ? String(text) : '';
    const activeUid = user?.user_id || readStorage('placebuddy_user_id', 'default_user');
    setExtractedResumeTextState(clean);
    writeStorage(resumeTextKey(activeUid), clean);
  }, [user]);

  const setResumeFile = useCallback((file) => {
    setResumeFileState(file || null);
    if (file && file.name) {
      const activeUid = user?.user_id || readStorage('placebuddy_user_id', 'default_user');
      setResumeFileNameState(file.name);
      writeStorage(resumeNameKey(activeUid), file.name);
    }
  }, [user]);

  const setCgpa = useCallback((val) => {
    const activeUid = user?.user_id || readStorage('placebuddy_user_id', 'default_user');
    const num = val === null || val === '' || val === undefined ? null : parseFloat(val);
    const valid = num !== null && Number.isFinite(num) ? Math.min(Math.max(num, 0), 10) : null;
    setCgpaState(valid);
    writeStorage(cgpaKey(activeUid), valid !== null ? String(valid) : '');
    writeStorage('placebuddy_cgpa', '');
  }, [user]);

  const logout = useCallback(() => {
    const uid = user?.user_id || readStorage('placebuddy_user_id', 'default_user') || 'default_user';
    writeStorage('placebuddy_token', '');
    writeStorage('placebuddy_user', '');
    writeStorage('placebuddy_user_id', '');
    writeStorage('placebuddy_target_role', '');
    writeStorage(targetRoleKey(uid), '');
    writeStorage('placebuddy_resume_text', '');
    writeStorage('placebuddy_resume_name', '');
    writeStorage(resumeTextKey(uid), '');
    writeStorage(resumeNameKey(uid), '');
    writeStorage('placebuddy_cgpa', '');
    writeStorage(cgpaKey(uid), '');
    writeStorage(`placebuddy_has_profile_${uid}`, '');
    writeStorage(`placebuddy_q10_score_${uid}`, '');
    writeStorage('placebuddy_q10_score', '');
    writeStorage('placebuddy_recent', '');
    writeStorage('placebuddy_recent_analyses', '');
    writeStorage(`placebuddy_recent_analyses_${uid}`, '');
    writeStorage('placebuddy_mcq_history', '');
    writeStorage(`placebuddy_mcq_history_${uid}`, '');
    writeStorage('placebuddy_deep_result', '');
    writeStorage('placebuddy_core_result', '');
    writeStorage('placebuddy_ats_result', '');
    setToken('');
    setUser(null);
    setHasProfile(false);
    setAuthWarning('');
    setResumeFileState(null);
    setResumeFileNameState('');
    setExtractedResumeTextState('');
    setInitialTargetRole('');
    setCgpaState(null);
    setIsOnboarded(false);
    setAuthLoading(false);
  }, [user]);

  const refreshAuthProfile = useCallback(async (activeToken = token) => {
    if (!activeToken) {
      setAuthLoading(false);
      return null;
    }
    try {
      const res = await apiFetch('/api/auth/me', {
        headers: { Authorization: `Bearer ${activeToken}` },
      });
      if (res.status === 401 || res.status === 403) {
        logout();
        return null;
      }
      if (!res.ok) {
        setAuthWarning(`Session refresh delayed (${res.status}). Using cached profile.`);
        setAuthLoading(false);
        return null;
      }
      const data = await res.json();
      setAuthWarning('');
      if (data?.user) {
        setUser(data.user);
        writeStorage('placebuddy_user', JSON.stringify(data.user));
        writeStorage('placebuddy_user_id', data.user.user_id);
        const uid = data.user.user_id;
        setResumeFileNameState(readStorage(resumeNameKey(uid), ''));
        setExtractedResumeTextState(readStorage(resumeTextKey(uid), ''));
      }
      if (data?.target_role) {
        const uid = data?.user?.user_id || userId;
        setInitialTargetRole(data.target_role);
        writeStorage(targetRoleKey(uid), data.target_role);
        writeStorage('placebuddy_target_role', '');
      }
      if (data?.cgpa !== null && data?.cgpa !== undefined) {
        const uid = data?.user?.user_id || userId;
        const num = parseFloat(data.cgpa);
        const valid = Number.isFinite(num) ? Math.min(Math.max(num, 0), 10) : null;
        setCgpaState(valid);
        writeStorage(cgpaKey(uid), valid !== null ? String(valid) : '');
      } else {
        setCgpaState(null);
      }
      const profReady = Boolean(data?.has_profile || data?.target_role);
      const uid = data?.user?.user_id || userId;
      writeStorage(`placebuddy_has_profile_${uid}`, profReady ? 'true' : '');
      setHasProfile(profReady);
      if (profReady) setIsOnboarded(true);
      return data;
    } catch {
      setAuthWarning('Unable to verify session with server right now. Using cached session.');
      return null;
    } finally {
      setAuthLoading(false);
    }
  }, [token, logout, setCgpa, userId]);

  useEffect(() => {
    const onUnauthorized = () => logout();
    window.addEventListener('placebuddy:unauthorized', onUnauthorized);
    return () => window.removeEventListener('placebuddy:unauthorized', onUnauthorized);
  }, [logout]);

  useEffect(() => {
    if (token) {
      refreshAuthProfile(token);
    } else {
      setAuthLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loginSuccess = useCallback(async (newToken, newUser) => {
    const prevUid = user?.user_id;
    const nextUid = newUser?.user_id || 'default_user';
    writeStorage('placebuddy_token', newToken);
    writeStorage('placebuddy_user', JSON.stringify(newUser));
    writeStorage('placebuddy_user_id', nextUid);
    if (prevUid && prevUid !== nextUid) {
      setResumeFileState(null);
    }
    setInitialTargetRole(readStorage(targetRoleKey(nextUid), ''));
    const nextCgpaRaw = readStorage(cgpaKey(nextUid), '');
    const nextCgpaNum = nextCgpaRaw ? parseFloat(nextCgpaRaw) : NaN;
    setCgpaState(Number.isFinite(nextCgpaNum) ? nextCgpaNum : null);
    setResumeFileNameState(readStorage(resumeNameKey(nextUid), ''));
    setExtractedResumeTextState(readStorage(resumeTextKey(nextUid), ''));
    setToken(newToken);
    setUser(newUser);
    setAuthLoading(false);
    return refreshAuthProfile(newToken);
  }, [refreshAuthProfile, user]);

  const completeOnboarding = useCallback((file, text, role, initialCgpa = null) => {
    const activeUid = user?.user_id || readStorage('placebuddy_user_id', 'default_user');
    setResumeFileState(file || null);
    const fileName = file?.name || '';
    setResumeFileNameState(fileName);
    setExtractedResumeTextState(text || '');
    setInitialTargetRole(role || '');
    writeStorage(resumeNameKey(activeUid), fileName);
    writeStorage(resumeTextKey(activeUid), text || '');
    writeStorage(targetRoleKey(activeUid), role || '');
    writeStorage('placebuddy_target_role', '');
    if (initialCgpa !== null && initialCgpa !== '' && initialCgpa !== undefined) {
      setCgpa(initialCgpa);
    }
    setHasProfile(true);
    setIsOnboarded(true);
  }, [setCgpa, user]);

  const resetOnboarding = useCallback(() => {
    setIsOnboarded(false);
  }, []);

  return (
    <AppContext.Provider
      value={{
        token,
        user,
        authLoading,
        authWarning,
        isAuthenticated,
        hasProfile,
        userId,
        resumeFile,
        setResumeFile,
        resumeFileName,
        setResumeFileName,
        resumeText: extractedResumeText,
        setResumeText,
        extractedResumeText,
        initialTargetRole,
        cgpa,
        setCgpa,
        isOnboarded,
        loginSuccess,
        logout,
        refreshAuthProfile,
        completeOnboarding,
        resetOnboarding,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export const useApp = () => {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside <AppProvider>');
  return ctx;
};
