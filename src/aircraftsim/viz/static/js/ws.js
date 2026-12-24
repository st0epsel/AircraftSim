// WebSocket client with automatic reconnect and a tiny pub/sub.
export class Link {
  constructor(path = "/ws/live") {
    this.url = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + path;
    this.handlers = {};
    this.open = false;
    this.connect();
  }
  on(type, fn) { (this.handlers[type] ||= []).push(fn); }
  emit(type, msg) { (this.handlers[type] || []).forEach((fn) => fn(msg)); }
  connect() {
    const ws = new WebSocket(this.url);
    this.ws = ws;
    ws.onopen = () => { this.open = true; this.emit("open"); };
    ws.onclose = () => {
      this.open = false; this.emit("close");
      setTimeout(() => this.connect(), 1000);
    };
    ws.onmessage = (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      this.emit(msg.type, msg);
    };
  }
  send(obj) {
    if (this.open && this.ws.readyState === 1) this.ws.send(JSON.stringify(obj));
  }
}
