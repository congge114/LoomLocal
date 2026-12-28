import AppKit
import Carbon
import Foundation
import WebKit
import Darwin

private weak var globalAppDelegate: LoomAppDelegate?

private func loomHotKeyHandler(
    _ nextHandler: EventHandlerCallRef?,
    _ event: EventRef?,
    _ userData: UnsafeMutableRawPointer?
) -> OSStatus {
    DispatchQueue.main.async {
        globalAppDelegate?.toggleMainWindow()
    }
    return noErr
}

private final class DropFolderWebView: WKWebView {
    var onDropFolder: ((String) -> Void)?

    override init(frame: CGRect, configuration: WKWebViewConfiguration) {
        super.init(frame: frame, configuration: configuration)
        registerForDraggedTypes([.fileURL])
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        if extractDroppedFolderPath(sender) != nil {
            return .copy
        }
        return super.draggingEntered(sender)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        if let folderPath = extractDroppedFolderPath(sender) {
            onDropFolder?(folderPath)
            return true
        }
        return super.performDragOperation(sender)
    }

    private func extractDroppedFolderPath(_ sender: NSDraggingInfo) -> String? {
        guard let urls = sender.draggingPasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]
        ) as? [URL] else {
            return nil
        }
        var isDir: ObjCBool = false
        for url in urls {
            if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
                return url.path
            }
        }
        return nil
    }
}

final class LoomAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKScriptMessageHandler {
    private var window: NSWindow!
    private var webView: DropFolderWebView!
    private var statusItem: NSStatusItem!
    private var engineProcess: Process?
    private var logFileHandle: FileHandle?
    private var hotKeyRefs: [EventHotKeyRef] = []
    private var enginePort: UInt16 = 8765
    private var sessionToken: String = ""
    private var isQuitting = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        globalAppDelegate = self
        NSApp.setActivationPolicy(.regular)
        setupMainMenu()
        setupStatusBarItem()
        registerGlobalHotKeys()

        enginePort = findFreeLoopbackPort()
        sessionToken = generateToken(length: 32)

        setupWindow()
        startPythonEngine()
        waitForEngineAndLoadUI()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showMainWindow()
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        unregisterGlobalHotKeys()
        stopPythonEngine()
    }

    private func registerGlobalHotKeys() {
        var eventType = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )
        InstallEventHandler(
            GetApplicationEventTarget(),
            loomHotKeyHandler,
            1,
            &eventType,
            nil,
            nil
        )

        let sig: OSType = 0x4C4F4F4D // 'LOOM'
        // 1. Option + Space (Spotlight-style quick summon)
        var ref1: EventHotKeyRef?
        let id1 = EventHotKeyID(signature: sig, id: 1)
        if RegisterEventHotKey(
            UInt32(kVK_Space),
            UInt32(optionKey),
            id1,
            GetApplicationEventTarget(),
            0,
            &ref1
        ) == noErr, let r1 = ref1 {
            hotKeyRefs.append(r1)
        }

        // 2. Cmd + Shift + K (developer quick summon)
        var ref2: EventHotKeyRef?
        let id2 = EventHotKeyID(signature: sig, id: 2)
        if RegisterEventHotKey(
            UInt32(kVK_ANSI_K),
            UInt32(cmdKey | shiftKey),
            id2,
            GetApplicationEventTarget(),
            0,
            &ref2
        ) == noErr, let r2 = ref2 {
            hotKeyRefs.append(r2)
        }
    }

    private func unregisterGlobalHotKeys() {
        for ref in hotKeyRefs {
            UnregisterEventHotKey(ref)
        }
        hotKeyRefs.removeAll()
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if isQuitting {
            return true
        }
        // Hide to macOS menu bar tray instead of killing the local watcher
        sender.orderOut(nil)
        return false
    }

    // MARK: - Menus & System Tray

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // App menu
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu(title: "LoomLocal")
        appMenu.addItem(withTitle: "隐藏 LoomLocal", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "退出 LoomLocal", action: #selector(quitApplication), keyEquivalent: "q")
        appMenuItem.submenu = appMenu

        // Edit menu (enables Cmd+C / Cmd+V / Cmd+X / Cmd+A inside WKWebView inputs!)
        let editMenuItem = NSMenuItem()
        mainMenu.addItem(editMenuItem)
        let editMenu = NSMenu(title: "编辑")
        editMenu.addItem(withTitle: "撤销", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "重做", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(withTitle: "剪切", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "拷贝", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "粘贴", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "全选", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu

        // Window menu
        let winMenuItem = NSMenuItem()
        mainMenu.addItem(winMenuItem)
        let winMenu = NSMenu(title: "窗口")
        winMenu.addItem(withTitle: "重新加载界面", action: #selector(reloadUI), keyEquivalent: "r")
        winMenu.addItem(withTitle: "最小化", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "关闭窗口到菜单栏", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        winMenuItem.submenu = winMenu

        NSApp.mainMenu = mainMenu
    }

    private func setupStatusBarItem() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let button = statusItem.button {
            if let sym = NSImage(systemSymbolName: "sparkle.magnifyingglass", accessibilityDescription: "LoomLocal") {
                sym.isTemplate = true
                button.image = sym
            } else {
                button.title = "L"
            }
            button.toolTip = "LoomLocal · 本地跨模态语义检索"
        }

        let menu = NSMenu()
        let openItem = NSMenuItem(title: "打开 / 隐藏 LoomLocal（⌥Space 或 ⌘⇧K）", action: #selector(toggleMainWindow), keyEquivalent: "")
        openItem.target = self
        menu.addItem(openItem)

        let reloadItem = NSMenuItem(title: "刷新界面", action: #selector(reloadUI), keyEquivalent: "")
        reloadItem.target = self
        menu.addItem(reloadItem)

        menu.addItem(NSMenuItem.separator())

        let quitItem = NSMenuItem(title: "退出（停止本地引擎）", action: #selector(quitApplication), keyEquivalent: "")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
    }

    @objc func toggleMainWindow() {
        if window.isVisible && NSApp.isActive {
            window.orderOut(nil)
        } else {
            showMainWindow()
        }
    }

    @objc private func showMainWindow() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        webView.evaluateJavaScript(
            "window.__LOOM_FOCUS_SEARCH__ && window.__LOOM_FOCUS_SEARCH__();",
            completionHandler: nil
        )
    }

    @objc private func reloadUI() {
        if let url = URL(string: "http://127.0.0.1:\(enginePort)/") {
            webView.load(URLRequest(url: url))
        }
    }

    @objc private func quitApplication() {
        isQuitting = true
        stopPythonEngine()
        NSApp.terminate(nil)
    }

    // MARK: - Native Window & WKWebView

    private func setupWindow() {
        let config = WKWebViewConfiguration()
        let contentController = WKUserContentController()
        contentController.add(self, name: "pickDirectory")
        contentController.add(self, name: "hideWindow")
        contentController.add(self, name: "retryStart")

        // Inject loopback engine URL, session token, and native macOS folder picker + window hide bridge
        let bridgeJS = """
        window.__LOCAL_KG_CONFIG__ = {
          baseUrl: 'http://127.0.0.1:\(enginePort)',
          token: '\(sessionToken)'
        };
        window.__LOOM_PICK_RESOLVERS__ = [];
        window.__LOOM_NATIVE__ = {
          pickDirectory: function() {
            return new Promise(function(resolve) {
              window.__LOOM_PICK_RESOLVERS__.push(resolve);
              window.webkit.messageHandlers.pickDirectory.postMessage({});
            });
          },
          hideWindow: function() {
            window.webkit.messageHandlers.hideWindow.postMessage({});
          }
        };
        """
        let script = WKUserScript(source: bridgeJS, injectionTime: .atDocumentStart, forMainFrameOnly: true)
        contentController.addUserScript(script)
        config.userContentController = contentController

        let rect = NSRect(x: 0, y: 0, width: 1280, height: 840)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "LoomLocal · 本地跨模态语义检索"
        window.minSize = NSSize(width: 920, height: 640)
        window.center()
        window.delegate = self
        window.isReleasedWhenClosed = false

        webView = DropFolderWebView(frame: rect, configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.onDropFolder = { [weak self] folderPath in
            guard let self = self,
                  let data = try? JSONSerialization.data(withJSONObject: [folderPath], options: []),
                  let arrStr = String(data: data, encoding: .utf8) else { return }
            let js = "window.__LOOM_ON_DROP_FOLDER__ && window.__LOOM_ON_DROP_FOLDER__((\(arrStr))[0]);"
            self.webView.evaluateJavaScript(js, completionHandler: nil)
        }
        window.contentView = webView

        // Show clean native splash while local Python engine boots (~0.5s)
        let splashHTML = """
        <!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="color-scheme" content="light dark">
        <style>
          body{margin:0;height:100vh;display:grid;place-items:center;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;
               background:#131315;color:#f4f4f6;}
          @media(prefers-color-scheme:light){body{background:#f6f6f7;color:#18181b;}}
          .box{text-align:center;max-width:380px;padding:24px}.dot{width:10px;height:10px;border-radius:50%;background:#0a84ff;margin:0 auto 14px;animation:p 1s ease-in-out infinite alternate}
          @keyframes p{from{opacity:.45;transform:scale(.9)}to{opacity:1;transform:scale(1.15)}}
          h1{font-size:17px;margin:0 0 8px;font-weight:650}p{font-size:13px;opacity:.72;margin:0;line-height:1.6}
        </style></head><body><div class="box"><div class="dot"></div><h1>LoomLocal</h1><p>正在启动本地离线检索引擎…<br>若系统弹出文件夹访问授权提示，点击「允许」后将自动进入。</p></div></body></html>
        """
        webView.loadHTMLString(splashHTML, baseURL: nil)

        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    // Native macOS bridge (NSOpenPanel directory picker + Esc window hide + error retry)
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        if message.name == "hideWindow" {
            DispatchQueue.main.async {
                self.window.orderOut(nil)
            }
            return
        }
        if message.name == "retryStart" {
            DispatchQueue.main.async {
                self.stopPythonEngine()
                self.enginePort = self.findFreeLoopbackPort()
                self.startPythonEngine()
                self.waitForEngineAndLoadUI()
            }
            return
        }
        guard message.name == "pickDirectory" else { return }
        DispatchQueue.main.async {
            let panel = NSOpenPanel()
            panel.title = "选择要建立本地索引的文件夹"
            panel.canChooseFiles = false
            panel.canChooseDirectories = true
            panel.allowsMultipleSelection = false
            panel.canCreateDirectories = false

            let result = panel.runModal()
            let chosenPath: String? = (result == .OK) ? panel.url?.path : nil
            let jsArg: String
            if let p = chosenPath,
               let data = try? JSONSerialization.data(withJSONObject: [p], options: []),
               let arrStr = String(data: data, encoding: .utf8) {
                jsArg = "(\(arrStr))[0]"
            } else {
                jsArg = "null"
            }
            let callbackJS = """
            (function(){
              var r = window.__LOOM_PICK_RESOLVERS__ && window.__LOOM_PICK_RESOLVERS__.shift();
              if (r) r(\(jsArg));
            })();
            """
            self.webView.evaluateJavaScript(callbackJS, completionHandler: nil)
        }
    }

    // MARK: - Local Python Engine Sidecar

    private func resolvePaths() -> (pythonBin: String, workDir: String, frontendDir: String, dataDir: String) {
        let fm = FileManager.default
        let resPath = Bundle.main.resourcePath ?? ""
        let info = Bundle.main.infoDictionary ?? [:]
        let projectRoot = (info["LoomProjectRoot"] as? String) ?? ""

        let bundledFrontend = (resPath as NSString).appendingPathComponent("frontend_dist")
        let projectFrontend = (projectRoot as NSString).appendingPathComponent("frontend/dist")
        let frontendDir = fm.fileExists(atPath: bundledFrontend) ? bundledFrontend : projectFrontend

        let bundledVenvPy = (resPath as NSString).appendingPathComponent("venv/bin/python")
        let projectVenvPy = (projectRoot as NSString).appendingPathComponent(".venv/bin/python")
        let pythonBin = fm.fileExists(atPath: bundledVenvPy) ? bundledVenvPy : projectVenvPy

        let bundledBackend = (resPath as NSString).appendingPathComponent("backend")
        let workDir = fm.fileExists(atPath: bundledBackend) ? resPath : projectRoot

        let projectData = (projectRoot as NSString).appendingPathComponent("data")
        let appSupportBase = NSSearchPathForDirectoriesInDomains(.applicationSupportDirectory, .userDomainMask, true).first ?? NSTemporaryDirectory()
        let fallbackData = (appSupportBase as NSString).appendingPathComponent("LoomLocal")
        let dataDir = fm.fileExists(atPath: projectData) ? projectData : fallbackData

        return (pythonBin, workDir, frontendDir, dataDir)
    }

    private func startPythonEngine() {
        let paths = resolvePaths()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: paths.pythonBin)
        proc.arguments = [
            "-m", "backend.main",
            "--host", "127.0.0.1",
            "--port", String(enginePort),
        ]
        proc.currentDirectoryURL = URL(fileURLWithPath: paths.workDir)

        var env = ProcessInfo.processInfo.environment
        env["LOCAL_KG_API_TOKEN"] = sessionToken
        env["LOCAL_KG_FRONTEND_DIR"] = paths.frontendDir
        env["LOCAL_KG_DATA_DIR"] = paths.dataDir
        env["LOCAL_KG_EMBEDDING_MODEL"] = env["LOCAL_KG_EMBEDDING_MODEL"] ?? "intfloat/multilingual-e5-small"
        env["PYTHONUNBUFFERED"] = "1"
        proc.environment = env

        let logDir = URL(fileURLWithPath: paths.dataDir)
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        let logFile = logDir.appendingPathComponent("engine.log")
        FileManager.default.createFile(atPath: logFile.path, contents: nil)
        if let fh = try? FileHandle(forWritingTo: logFile) {
            fh.seekToEndOfFile()
            self.logFileHandle = fh
            proc.standardOutput = fh
            proc.standardError = fh
        }

        do {
            try proc.run()
            self.engineProcess = proc
        } catch {
            showStartupError("无法启动本地 Python 引擎：\(error.localizedDescription)\nPython 路径：\(paths.pythonBin)")
        }
    }

    private func stopPythonEngine() {
        guard let proc = engineProcess, proc.isRunning else { return }
        proc.terminate()
        let deadline = Date().addingTimeInterval(2.0)
        while proc.isRunning && Date() < deadline {
            usleep(50_000)
        }
        if proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
        }
        engineProcess = nil
    }

    private func waitForEngineAndLoadUI() {
        guard let healthURL = URL(string: "http://127.0.0.1:\(enginePort)/api/health") else { return }
        var req = URLRequest(url: healthURL)
        req.setValue("Bearer \(sessionToken)", forHTTPHeaderField: "Authorization")
        req.timeoutInterval = 1.5

        // Dedicated session with system proxy explicitly disabled for 127.0.0.1 loopback
        let sessionCfg = URLSessionConfiguration.ephemeral
        sessionCfg.connectionProxyDictionary = [:]
        sessionCfg.timeoutIntervalForRequest = 1.5
        sessionCfg.timeoutIntervalForResource = 2.0
        let localSession = URLSession(configuration: sessionCfg)

        DispatchQueue.global(qos: .userInitiated).async {
            var attempt = 0
            while !self.isQuitting {
                if let proc = self.engineProcess, !proc.isRunning {
                    let code = proc.terminationStatus
                    DispatchQueue.main.async {
                        self.showStartupError("本地检索引擎意外退出（exit code \(code)），请检查 data/engine.log。")
                    }
                    return
                }

                let sem = DispatchSemaphore(value: 0)
                var ok = false
                let task = localSession.dataTask(with: req) { _, resp, _ in
                    if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                        ok = true
                    }
                    sem.signal()
                }
                task.resume()
                _ = sem.wait(timeout: .now() + 2.0)

                if ok {
                    DispatchQueue.main.async {
                        if let appURL = URL(string: "http://127.0.0.1:\(self.enginePort)/") {
                            self.webView.load(URLRequest(url: appURL))
                        }
                    }
                    return
                }

                attempt += 1
                // Poll briskly at first (250ms), then gently (600ms) while waiting on macOS permission prompt
                usleep(attempt < 40 ? 250_000 : 600_000)
            }
        }
    }

    private func showStartupError(_ msg: String) {
        let escaped = msg.replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: "\n", with: "<br>")
        let html = """
        <!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="color-scheme" content="light dark">
        <style>
          body{margin:0;height:100vh;display:grid;place-items:center;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;background:#131315;color:#f4f4f6;}
          @media(prefers-color-scheme:light){body{background:#f6f6f7;color:#18181b;}}
          .card{max-width:420px;padding:28px;border-radius:14px;background:rgba(128,128,128,.08);text-align:center;}
          h2{font-size:17px;margin:0 0 10px;}p{font-size:13px;opacity:.76;line-height:1.6;margin:0 0 18px;}
          button{height:38px;padding:0 18px;border-radius:8px;border:none;background:#f4f4f6;color:#131315;font-weight:600;font-size:13px;cursor:pointer;}
          @media(prefers-color-scheme:light){button{background:#18181b;color:#fff;}}
          details{margin-top:16px;text-align:left;font-size:12px;opacity:.7;}
          code{display:block;margin-top:6px;padding:8px;border-radius:6px;background:rgba(128,128,128,.12);word-break:break-all;}
        </style></head><body><div class="card">
          <h2>本地服务暂时没启动起来</h2>
          <p>可能是首次授权尚未完成，或本机 Python 环境被临时占用。点击下方按钮重试即可。</p>
          <button onclick="window.webkit.messageHandlers.retryStart.postMessage({})">重新启动并连接</button>
          <details><summary>查看技术详情</summary><code>\(escaped)</code></details>
        </div></body></html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }

    // MARK: - Helpers

    private func findFreeLoopbackPort() -> UInt16 {
        let sock = socket(AF_INET, SOCK_STREAM, 0)
        guard sock >= 0 else { return 8765 }
        defer { close(sock) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(sock, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else { return 8765 }
        var boundAddr = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameRes = withUnsafeMutablePointer(to: &boundAddr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(sock, $0, &len)
            }
        }
        guard nameRes == 0 else { return 8765 }
        return UInt16(bigEndian: boundAddr.sin_port)
    }

    private func generateToken(length: Int) -> String {
        let chars = Array("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        var out = ""
        out.reserveCapacity(length)
        for _ in 0..<length {
            out.append(chars[Int.random(in: 0..<chars.count)])
        }
        return out
    }
}

let app = NSApplication.shared
let delegate = LoomAppDelegate()
app.delegate = delegate
app.run()
