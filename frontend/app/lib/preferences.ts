// Settings kept in this browser (localStorage). Thresholds and the camera are
// also sent to the backend; the alert options only live here.

export interface Settings {
    slumpThreshold: number;
    fhpThreshold: number;
    browserNotify: boolean;
    soundAlert: boolean;
    alertIntervalMin: number;
    cameraSource: string;
    cameraCustomUrl: string;
}

export const DEFAULT_SETTINGS: Settings = {
    slumpThreshold: 11,
    fhpThreshold: 0.29,
    browserNotify: false,
    soundAlert: true,
    alertIntervalMin: 10,
    cameraSource: "0",
    cameraCustomUrl: "",
};

// Key kept from the app's earlier name so saved settings carry over
const STORAGE_KEY = "ergoside_settings";

export function loadSettings(): Settings {
    if (typeof window === "undefined") return DEFAULT_SETTINGS;
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        return raw ? { ...DEFAULT_SETTINGS, ...JSON.parse(raw) } : DEFAULT_SETTINGS;
    } catch {
        return DEFAULT_SETTINGS;
    }
}

export function saveSettings(settings: Settings): void {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
}
