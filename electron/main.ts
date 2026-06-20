import { app, BrowserWindow, Menu } from "electron";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

let win: BrowserWindow | null = null;
process.env.DIST = path.join(__dirname, "../dist");

function createWindow() {
  Menu.setApplicationMenu(null);

  win = new BrowserWindow({
    width: 1600,
    height: 1000,
    minWidth: 1600,
    minHeight: 1000,
    titleBarStyle: "hidden",
    titleBarOverlay: {
      color: "#e0f7fa",
      symbolColor: "#2b2d42",
      height: 36,
    },
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
    icon: path.join(__dirname, "../dist/favicon.ico"),
  });

  win.maximize();

  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (e) => e.preventDefault());

  // Disable zoom
  win.webContents.on('did-finish-load', () => {
    win?.webContents.setZoomFactor(1);
    win?.webContents.setVisualZoomLevelLimits(1, 1);
  });

  win.webContents.on('before-input-event', (event, input) => {
    if (input.control && ['+', '-', '0', '='].includes(input.key)) {
      event.preventDefault();
    }
  });

  if (process.env.VITE_DEV_SERVER_URL) {
    win.loadURL(process.env.VITE_DEV_SERVER_URL);
  } else {
    win.loadFile(path.join(process.env.DIST!, "index.html"));
  }

  win.on("closed", () => {
    win = null;
  });
}

app.whenReady().then(() => {
  createWindow();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
