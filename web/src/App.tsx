import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type MouseEvent,
} from "react";
import {
  RTVIEvent,
  type PipecatClient,
  type TransportState,
} from "@pipecat-ai/client-js";
import { ConsoleTemplate, ThemeProvider } from "@pipecat-ai/voice-ui-kit";

import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "@pipecat-ai/voice-ui-kit/styles";
import "./App.css";

const startBotParams = { endpoint: "/api/session" };
const clientOptions = { enableMic: true, enableCam: false };

const ACTIVE_CALL_STATES = new Set<TransportState>([
  "authenticating",
  "authenticated",
  "connecting",
  "connected",
  "ready",
  "disconnecting",
]);

let currentGuestName = "";
let onCallActiveChange: ((active: boolean) => void) | null = null;

function offerParams() {
  const trimmed = currentGuestName.trim();
  const query = trimmed ? `?guest_name=${encodeURIComponent(trimmed)}` : "";
  return {
    webrtcRequestParams: {
      endpoint: `${window.location.origin}/api/offer${query}`,
    },
  };
}

function bindSession(client: PipecatClient) {
  const audio = new Audio();
  audio.autoplay = true;
  // The connect click is the user gesture. Play once here so a later
  // srcObject assignment is allowed to start.
  const unlock = () => {
    audio.play().catch(() => {});
  };
  document.addEventListener("pointerdown", unlock, { once: true });

  const playReceivers = () => {
    const pc = (
      client.transport as { pc?: RTCPeerConnection } | undefined
    )?.pc;
    if (!pc) return;
    const tracks = pc
      .getReceivers()
      .map((receiver) => receiver.track)
      .filter((track): track is MediaStreamTrack => track?.kind === "audio");
    if (!tracks.length) return;
    const current = audio.srcObject as MediaStream | null;
    if (current?.getAudioTracks()[0]?.id === tracks[0].id) return;
    audio.srcObject = new MediaStream(tracks);
    audio.play().catch((error: unknown) => {
      console.warn("bot audio", error);
    });
    // The UI kit plays the track itself once it unmutes. Hand off so the
    // same speech is not heard twice.
    for (const track of tracks) {
      track.addEventListener(
        "unmute",
        () => {
          audio.srcObject = null;
        },
        { once: true },
      );
    }
  };

  client.on(RTVIEvent.TransportStateChanged, (state: TransportState) => {
    onCallActiveChange?.(ACTIVE_CALL_STATES.has(state));
  });
  client.on(RTVIEvent.Connected, () => {
    onCallActiveChange?.(true);
    const pc = (
      client.transport as { pc?: RTCPeerConnection } | undefined
    )?.pc;
    pc?.addEventListener("track", playReceivers);
    playReceivers();
  });
  client.on(RTVIEvent.Disconnected, () => {
    onCallActiveChange?.(false);
    fetch("/api/session", { method: "DELETE" }).catch(() => {});
  });
}

type ClientConfig = {
  title: string;
  askGuestName: boolean;
};

const DEFAULT_CONFIG: ClientConfig = {
  title: "Phonon",
  askGuestName: false,
};

const CONNECT_LOCK_ATTR = "guestNameLocked";
const CONNECT_LOCK_TITLE = "Enter your name above to enable Connect";

function isConnectButton(button: HTMLButtonElement): boolean {
  return button.textContent?.trim() === "Connect";
}

function findConnectButton(container: HTMLElement): HTMLButtonElement | null {
  const buttons = container.querySelectorAll<HTMLButtonElement>(
    'button[data-slot="button"]',
  );
  for (const button of buttons) {
    if (isConnectButton(button)) {
      return button;
    }
  }
  return null;
}

function unlockButton(button: HTMLButtonElement) {
  const label = button.textContent?.trim();
  if (button.dataset[CONNECT_LOCK_ATTR]) {
    delete button.dataset[CONNECT_LOCK_ATTR];
  }
  if (button.getAttribute("aria-disabled") === "true") {
    button.removeAttribute("aria-disabled");
  }
  if (button.title === CONNECT_LOCK_TITLE) {
    button.removeAttribute("title");
  }
  const parent = button.parentElement;
  if (parent?.tagName === "SPAN" && parent.style.cursor === "not-allowed") {
    parent.style.cursor = "";
  }
  // Only re-enable when the button is in an interactive Connect/Disconnect
  // state; leave React's own `disabled` intact for Initializing/Connecting/Error.
  if ((label === "Connect" || label === "Disconnect") && button.disabled) {
    button.disabled = false;
  }
}

function lockConnectButton(button: HTMLButtonElement) {
  if (button.dataset[CONNECT_LOCK_ATTR] !== "true") {
    button.dataset[CONNECT_LOCK_ATTR] = "true";
  }
  if (!button.disabled) {
    button.disabled = true;
  }
  if (button.getAttribute("aria-disabled") !== "true") {
    button.setAttribute("aria-disabled", "true");
  }
  if (button.title !== CONNECT_LOCK_TITLE) {
    button.title = CONNECT_LOCK_TITLE;
  }
  const parent = button.parentElement;
  if (parent?.tagName === "SPAN" && parent.style.cursor !== "not-allowed") {
    parent.style.cursor = "not-allowed";
  }
}

export default function App() {
  const [config, setConfig] = useState<ClientConfig>(DEFAULT_CONFIG);
  const [guestName, setGuestName] = useState("");
  const [callActive, setCallActive] = useState(false);
  const [nudgeInput, setNudgeInput] = useState(false);

  const consoleContainerRef = useRef<HTMLDivElement | null>(null);
  const guestInputRef = useRef<HTMLInputElement | null>(null);
  const nudgeTimerRef = useRef<number | null>(null);

  useEffect(() => {
    onCallActiveChange = setCallActive;
    return () => {
      if (onCallActiveChange === setCallActive) {
        onCallActiveChange = null;
      }
    };
  }, []);

  useEffect(() => {
    return () => {
      if (nudgeTimerRef.current !== null) {
        window.clearTimeout(nudgeTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/config")
      .then((res) => (res.ok ? res.json() : null))
      .then(
        (
          data: { title?: unknown; ask_guest_name?: unknown } | null,
        ) => {
          if (cancelled || !data) return;
          const nextTitle =
            typeof data.title === "string" && data.title.trim()
              ? data.title.trim()
              : DEFAULT_CONFIG.title;
          const nextAskGuestName = Boolean(data.ask_guest_name);
          setConfig({ title: nextTitle, askGuestName: nextAskGuestName });
          document.title = nextTitle;
        },
      )
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const trimmedGuestName = guestName.trim();
  const connectBlocked =
    config.askGuestName && !trimmedGuestName && !callActive;

  // Focus the guest name input once podcast mode activates and no name is set.
  useEffect(() => {
    if (config.askGuestName && !callActive && !currentGuestName.trim()) {
      guestInputRef.current?.focus();
    }
  }, [config.askGuestName, callActive]);

  // ConsoleTemplate does not expose a prop to disable its header ConnectButton.
  // Sync the Connect button's disabled state directly (only when its label is
  // literally "Connect", so "Disconnect" and loading states are never touched).
  useEffect(() => {
    const container = consoleContainerRef.current;
    if (!container) return;

    const syncConnectButton = () => {
      const lockedButtons = container.querySelectorAll<HTMLButtonElement>(
        'button[data-guest-name-locked="true"]',
      );
      for (const button of lockedButtons) {
        if (!connectBlocked || !isConnectButton(button)) {
          unlockButton(button);
        }
      }

      if (connectBlocked) {
        const connectBtn = findConnectButton(container);
        if (connectBtn) {
          lockConnectButton(connectBtn);
        }
      }
    };

    syncConnectButton();

    if (!config.askGuestName) {
      return;
    }

    const observer = new MutationObserver(syncConnectButton);
    observer.observe(container, {
      childList: true,
      subtree: true,
      characterData: true,
      attributes: true,
      attributeFilter: ["disabled"],
    });

    return () => {
      observer.disconnect();
    };
  }, [config.askGuestName, connectBlocked]);

  const promptForGuestName = useCallback(() => {
    guestInputRef.current?.focus();
    setNudgeInput(false);
    if (nudgeTimerRef.current !== null) {
      window.clearTimeout(nudgeTimerRef.current);
    }
    window.requestAnimationFrame(() => {
      setNudgeInput(true);
      nudgeTimerRef.current = window.setTimeout(() => {
        setNudgeInput(false);
        nudgeTimerRef.current = null;
      }, 400);
    });
  }, []);

  const handleConsoleClickCapture = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (!connectBlocked) return;
      const target = event.target;
      if (!(target instanceof Element)) return;

      const clickedButton = target.closest<HTMLButtonElement>(
        'button[data-slot="button"]',
      );
      const clickedDisabledWrapper = target.closest("span")?.querySelector(
        'button[data-guest-name-locked="true"]',
      );

      if (
        (clickedButton && isConnectButton(clickedButton)) ||
        clickedDisabledWrapper
      ) {
        event.preventDefault();
        event.stopPropagation();
        promptForGuestName();
      }
    },
    [connectBlocked, promptForGuestName],
  );

  const handleGuestInputKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (event.key !== "Enter" || callActive) return;
      if (!trimmedGuestName) {
        event.preventDefault();
        promptForGuestName();
        return;
      }
      event.currentTarget.blur();
      const container = consoleContainerRef.current;
      if (!container) return;
      const connectBtn = findConnectButton(container);
      if (connectBtn && !connectBtn.disabled) {
        connectBtn.focus();
      }
    },
    [callActive, trimmedGuestName, promptForGuestName],
  );

  const bannerStateClass = callActive
    ? "guest-banner--active"
    : trimmedGuestName
      ? "guest-banner--ready"
      : "guest-banner--needs-name";

  return (
    <ThemeProvider>
      <div className="w-full h-dvh bg-background flex flex-col">
        {config.askGuestName && (
          <div className={`guest-banner ${bannerStateClass}`}>
            <div className="guest-banner__inner">
              <div className="guest-banner__label-group">
                <label htmlFor="guest-name-input" className="guest-banner__label">
                  Guest Name
                </label>
                {!callActive && (
                  <span
                    className={`guest-banner__badge ${
                      trimmedGuestName
                        ? "guest-banner__badge--ready"
                        : "guest-banner__badge--required"
                    }`}
                  >
                    {trimmedGuestName ? "Ready" : "Required"}
                  </span>
                )}
              </div>

              <input
                ref={guestInputRef}
                id="guest-name-input"
                type="text"
                required
                autoFocus={!callActive && !trimmedGuestName}
                maxLength={60}
                autoComplete="name"
                placeholder="Type your name to join..."
                value={guestName}
                disabled={callActive}
                onKeyDown={handleGuestInputKeyDown}
                onChange={(event) => {
                  const next = event.target.value;
                  currentGuestName = next;
                  setGuestName(next);
                }}
                className={`guest-banner__input${
                  nudgeInput ? " guest-banner__input--nudge" : ""
                }`}
              />

              <span
                className={`guest-banner__status ${
                  callActive
                    ? "guest-banner__status--active"
                    : trimmedGuestName
                      ? "guest-banner__status--ready"
                      : "guest-banner__status--needs-name"
                }`}
                aria-live="polite"
              >
                {callActive ? (
                  <>
                    <span className="guest-banner__live-dot" aria-hidden="true" />
                    {trimmedGuestName ? `On air as ${trimmedGuestName}` : "On air"}
                  </>
                ) : trimmedGuestName ? (
                  <>
                    <svg
                      width="15"
                      height="15"
                      viewBox="0 0 16 16"
                      fill="none"
                      aria-hidden="true"
                    >
                      <path
                        d="M3.5 8.5L6.5 11.5L12.5 4.5"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                    Ready to join as {trimmedGuestName}
                  </>
                ) : (
                  "Enter your name to enable Connect"
                )}
              </span>
            </div>
          </div>
        )}
        <div
          ref={consoleContainerRef}
          onClickCapture={handleConsoleClickCapture}
          className="flex-1 w-full"
          style={{ minHeight: 0 }}
        >
          <ConsoleTemplate
            transportType="smallwebrtc"
            titleText={config.title}
            userLabelText={
              config.askGuestName && trimmedGuestName
                ? trimmedGuestName
                : undefined
            }
            clientOptions={clientOptions}
            startBotParams={startBotParams}
            startBotResponseTransformer={offerParams}
            onClient={bindSession}
            noUserVideo
            noBotVideo
            noScreenControl
            noDTMF
            noTextInput
            textRenderMode="instant"
          />
        </div>
      </div>
    </ThemeProvider>
  );
}
