#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
APP_NAME="LoomLocal"
APP_BUNDLE="$DIST_DIR/${APP_NAME}.app"
CONTENTS="$APP_BUNDLE/Contents"
MACOS_DIR="$CONTENTS/MacOS"
RES_DIR="$CONTENTS/Resources"
ICONSET_DIR="$DIST_DIR/_AppIcon.iconset"

echo "[1/5] Building production React frontend..."
(cd "$ROOT_DIR/frontend" && npm run build)

echo "[2/5] Preparing macOS .app bundle structure..."
rm -rf "$APP_BUNDLE" "$ICONSET_DIR"
mkdir -p "$MACOS_DIR" "$RES_DIR"

echo "[3/5] Generating native AppIcon.icns..."
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/scripts/generate_app_icon.py" "$ICONSET_DIR"
iconutil -c icns "$ICONSET_DIR" -o "$RES_DIR/AppIcon.icns"
rm -rf "$ICONSET_DIR"

echo "[4/5] Compiling native ARM64 Swift shell (WKWebView + NSStatusItem)..."
swiftc \
  -O \
  -framework AppKit \
  -framework Carbon \
  -framework WebKit \
  -framework Foundation \
  "$ROOT_DIR/macos-app/LoomLocalApp.swift" \
  -o "$MACOS_DIR/$APP_NAME"

# Bundle compiled frontend and Python source code inside Resources
cp -R "$ROOT_DIR/frontend/dist" "$RES_DIR/frontend_dist"
mkdir -p "$RES_DIR/backend"
rsync -a --exclude='__pycache__' --exclude='*.pyc' "$ROOT_DIR/backend/" "$RES_DIR/backend/"

cat > "$CONTENTS/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>zh_CN</string>
  <key>CFBundleDisplayName</key>
  <string>LoomLocal</string>
  <key>CFBundleExecutable</key>
  <string>${APP_NAME}</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>local.loom.search</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>LoomLocal</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
  <key>NSDocumentsFolderUsageDescription</key>
  <string>LoomLocal 需要访问本地文稿目录以建立 100% 离线语义索引，所有数据仅保存在本机。</string>
  <key>NSDesktopFolderUsageDescription</key>
  <string>LoomLocal 需要访问本地桌面目录以建立 100% 离线语义索引，所有数据仅保存在本机。</string>
  <key>NSDownloadsFolderUsageDescription</key>
  <string>LoomLocal 需要访问本地下载目录以建立 100% 离线语义索引，所有数据仅保存在本机。</string>
  <key>LoomProjectRoot</key>
  <string>${ROOT_DIR}</string>
</dict>
</plist>
EOF

echo "[5/5] Ad-hoc codesigning ${APP_BUNDLE}..."
codesign --force --deep --sign - "$APP_BUNDLE"

echo ""
echo "Built successfully: $APP_BUNDLE"
du -sh "$APP_BUNDLE"
