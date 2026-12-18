import Constants from 'expo-constants';
import { Platform } from 'react-native';

function resolveDefaultApiUrl(): string {
  const envUrl = process.env.EXPO_PUBLIC_API_URL;
  if (envUrl && envUrl.trim()) {
    return envUrl.trim().replace(/\s+/g, '');
  }

  // Trên trình duyệt Web chạy cục bộ: kết nối thẳng localhost:5000
  if (Platform.OS === 'web' && typeof window !== 'undefined' && window.location?.hostname) {
    return `http://${window.location.hostname}:5000/api`;
  }

  // Tự động lấy IP máy chủ LAN từ Expo Metro hostUri (không bao giờ lo lệch IP Wi-Fi khi đổi mạng)
  const hostUri =
    Constants.expoConfig?.hostUri ||
    (Constants as any).manifest2?.extra?.expoGo?.debuggerHost ||
    (Constants as any).manifest?.debuggerHost;
  if (typeof hostUri === 'string' && hostUri.includes(':')) {
    const lanHost = hostUri.split(':')[0];
    if (lanHost && lanHost !== 'localhost' && lanHost !== '127.0.0.1') {
      return `http://${lanHost}:5000/api`;
    }
  }

  if (Platform.OS === 'android') {
    return 'http://10.0.2.2:5000/api';
  }
  return 'http://127.0.0.1:5000/api';
}

export const API_URL = resolveDefaultApiUrl();
export const TOKEN_KEY = 'token';

export const COLORS = {
  primary: '#2E7D4F',
  primaryDark: '#1F5C39',
  primarySoft: '#E6F2EA',
  bg: '#F6F7F2',
  card: '#FFFFFF',
  ink: '#1B2A22',
  muted: '#5B6B62',
  border: '#D5DCD1',
  placeholder: '#8A978F',
  error: '#B3261E',
  errorBg: '#FDECEA',
};