"""學術共鳴防空洞：可本機執行的展示原型（非醫療或諮商系統）。"""
from __future__ import annotations

import json
import logging
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Generator
from urllib.parse import parse_qs, urlparse
from model_service import predict as macbert_predict

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "emotion_diary.db"
LOG_PATH = BASE_DIR / "server.log"
logging.basicConfig(filename=LOG_PATH, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")

EMOTION_RULES = {
    "焦慮": ["焦慮", "緊張", "害怕", "擔心", "恐慌", "壓力", "來不及", "睡不著", "不安"],
    "悲傷": ["難過", "悲傷", "想哭", "哭", "失落", "孤單", "寂寞", "沮喪", "低落", "無力"],
    "憤怒": ["生氣", "憤怒", "討厭", "受不了", "煩", "爛", "不公平", "氣死"],
    "平靜": ["平靜", "放鬆", "安心", "還好", "穩定", "休息", "慢慢來"],
    "希望": ["希望", "有進展", "完成", "做到", "期待", "加油", "有信心", "順利"],
}
STRESS_RULES = {
    "論文寫作": ["論文", "文獻", "口試", "研究", "寫作", "章節", "投稿"],
    "導師關係": ["教授", "老師", "導師", "指導", "meeting", "會議"],
    "實驗／程式卡關": ["實驗", "數據", "程式", "模型", "bug", "debug", "跑不出", "結果"],
    "生涯就業": ["工作", "求職", "履歷", "面試", "畢業", "未來", "就業"],
    "個人生活": ["家人", "朋友", "感情", "生活", "健康", "睡眠", "失眠"],
}
RISK_PATTERNS = [r"自殺", r"自[我己]傷", r"傷害自己", r"不想活", r"活不下去", r"結束生命", r"去死", r"想死"]
TOXIC_PATTERNS = RISK_PATTERNS + [r"殺了你", r"白痴", r"廢物", r"滾"]
NICKNAMES = ["跑不出數據的碩二", "被教授已讀的苦主", "文獻探討卡關中", "今晚只想躺平", "實驗室夜貓", "海報趕工中"]
HIGH_AROUSAL_WORDS = ["興奮", "激動", "焦慮", "緊張", "恐慌", "生氣", "憤怒", "急", "崩潰"]
LOW_AROUSAL_WORDS = ["平靜", "放鬆", "疲倦", "累", "無力", "躺", "睡", "休息"]

RAG_GUIDES = {
    "論文寫作": {"title": "把論文縮成可開始的一步", "keywords": ["論文", "文獻", "寫作", "章節"], "tip": "試著把今天的目標改成一個 15 分鐘能完成的動作：列三個小標、讀一篇摘要，或只改一段文字。"},
    "導師關係": {"title": "準備一次低壓的溝通", "keywords": ["教授", "導師", "老師", "會議"], "tip": "會談前先寫下：目前進度、一個具體困難、以及一個希望得到的回饋，讓對話更容易開始。"},
    "實驗／程式卡關": {"title": "從卡關中找下一個驗證點", "keywords": ["實驗", "程式", "bug", "數據", "模型"], "tip": "先記錄可重現的最小錯誤、已嘗試的方法與下一個要驗證的假設；卡住不等於能力不足。"},
    "生涯就業": {"title": "把未來焦慮拉回可控範圍", "keywords": ["工作", "求職", "履歷", "未來"], "tip": "今天只選一件可控的事：整理一項作品、更新一段履歷，或找一位學長姐聊 20 分鐘。"},
    "個人生活": {"title": "先恢復一點基本能量", "keywords": ["家人", "感情", "睡眠", "生活"], "tip": "先確認最基本的需求：喝水、吃點東西、離開螢幕幾分鐘，或傳訊息給信任的人。"},
}


def now() -> datetime: return datetime.now(timezone.utc)
def iso() -> str: return now().astimezone().isoformat()

@contextmanager
def get_db() -> Generator[sqlite3.Connection, None, None]:
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    try:
        yield db; db.commit()
    finally: db.close()

def add_column_if_missing(db: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if column not in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

def init_db() -> None:
    with get_db() as db:
        db.execute("CREATE TABLE IF NOT EXISTS profiles (user_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, school_id TEXT NOT NULL, consent INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, emotion TEXT NOT NULL, score REAL NOT NULL, stress_source TEXT NOT NULL, risk_alert INTEGER NOT NULL, created_at TEXT NOT NULL)""")
        add_column_if_missing(db, "entries", "user_id", "TEXT NOT NULL DEFAULT 'demo'")
        add_column_if_missing(db, "entries", "arousal", "REAL NOT NULL DEFAULT 0")
        db.execute("CREATE TABLE IF NOT EXISTS waiting_pool (user_id TEXT PRIMARY KEY, school_id TEXT NOT NULL, stress_source TEXT NOT NULL, joined_at TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS rooms (room_id TEXT PRIMARY KEY, school_id TEXT NOT NULL, stress_source TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS room_members (room_id TEXT NOT NULL, user_id TEXT NOT NULL, nickname TEXT NOT NULL, PRIMARY KEY(room_id,user_id))")
        db.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, room_id TEXT NOT NULL, user_id TEXT NOT NULL, body TEXT NOT NULL, created_at TEXT NOT NULL)")

def matches(text: str, words: list[str]) -> int: return sum(text.lower().count(word.lower()) for word in words)

def quadrant_for(valence: float, arousal: float) -> dict:
    """依 Russell 的 Valence × Arousal 四象限回傳產品策略。"""
    if valence < 0 and arousal >= 0:
        return {"key": "tense", "label": "高喚醒不愉快", "emotion_hint": "焦慮／緊繃", "strategy": "先穩定、再處理", "prompt": "現在先不必急著找答案，先讓身體慢下來。", "steps": ["做一次 5-4-3-2-1 Grounding：找出 5 個看見的物品、4 個可觸碰的感受、3 個聽到的聲音、2 個聞到的氣味、1 個嚐到的味道。", "緩慢吸氣 4 拍、吐氣 6 拍，重複 6 次；若不舒服可隨時停止。", "感覺稍微平穩後，再用一句話寫下：『現在最讓我困擾的是……』，只處理下一個小問題。"]}
    if valence < 0 and arousal < 0:
        return {"key": "low", "label": "低喚醒不愉快", "emotion_hint": "低落／疲憊", "strategy": "接納與微小行動", "prompt": "不需要強迫自己振作；先讓感受存在，再做一點點可行的事。", "steps": ["用一句不批判自己的話命名感受，例如：『我現在很累，也有點低落。』", "選一件 5 分鐘內能開始的事：喝水、洗臉、開啟文件並寫標題，或走到窗邊。", "完成後安排一個小小的生活參與：吃點東西、曬太陽、洗澡，或傳訊息給信任的人。"]}
    if valence >= 0 and arousal >= 0:
        return {"key": "energized", "label": "高喚醒愉快", "emotion_hint": "活力／興奮", "strategy": "聚焦目標、避免衝動", "prompt": "這股動力很珍貴，將它放進一個清楚、有限的下一步。", "steps": ["選出今天最重要的一件事，先寫下完成它的 25 分鐘下一步。", "設定結束點，例如：『整理三篇文獻摘要就休息』，避免同時開太多任務。", "重大承諾、花費或衝突回覆先停 24 小時，再在平穩時決定。"]}
    return {"key": "calm", "label": "低喚醒愉快", "emotion_hint": "平靜／放鬆", "strategy": "維持健康節奏", "prompt": "這份穩定值得保留；不用追求更多，只要照顧好當下。", "steps": ["快速確認基本節奏：今天是否有喝水、吃飯、活動身體與準備睡眠？", "花 1 分鐘留意呼吸、身體接觸椅子的感覺，或周遭的一個聲音。", "記下一件今天值得保留的正向經驗，並安排一段安靜專注或真正休息。"]}

def analyze_text(text: str, selected_source: str | None) -> dict:
    es = {k: matches(text, v) for k, v in EMOTION_RULES.items()}
    emotion = max(es, key=es.get) if any(es.values()) else "平靜"
    ss = {k: matches(text, v) for k, v in STRESS_RULES.items()}
    source = selected_source or (max(ss, key=ss.get) if any(ss.values()) else "尚未明確")
    risk = any(re.search(p, text, re.I) for p in RISK_PATTERNS)
    positive, negative = es["希望"] + es["平靜"], es["焦慮"] + es["悲傷"] + es["憤怒"]
    valence = max(-1.0, min(1.0, (positive-negative) / max(2, positive+negative)))
    high, low = matches(text, HIGH_AROUSAL_WORDS), matches(text, LOW_AROUSAL_WORDS)
    arousal = max(-1.0, min(1.0, (high-low) / max(2, high+low)))
    if risk: valence = min(valence, -0.9)
    model_prediction = macbert_predict(text)
    if model_prediction:
        valence, arousal = model_prediction["valence"], model_prediction["arousal"]
    guide = RAG_GUIDES.get(source, {"title": "先讓感受被看見", "tip": "你不需要馬上找出答案；試著寫下現在最需要被理解的是什麼。"})
    quadrant = quadrant_for(valence, arousal)
    reply = f"喵，我有聽見。你現在較接近「{quadrant['emotion_hint']}」的位置；{quadrant['prompt']}"
    return {"emotion": emotion, "valence": round(valence,2), "arousal": round(arousal,2), "stress_source": source, "risk_alert": risk, "guide": guide, "quadrant": quadrant, "response": reply, "model_used": model_prediction["model_used"] if model_prediction else "規則式基線（等待 MacBERT 微調模型）"}

def crisis_payload() -> dict:
    return {"risk_alert": True, "message": "你不需要獨自承受。若有立即傷害自己或他人的危險，請撥 119／110；也可聯絡台灣 1925 安心專線、1995 生命線或 1980 張老師。", "allow_companion": False}

def clean_rooms(db: sqlite3.Connection) -> None:
    cutoff = (now() - timedelta(minutes=30)).isoformat(); expiry = now().isoformat()
    db.execute("DELETE FROM waiting_pool WHERE joined_at < ?", (cutoff,))
    ids = [r[0] for r in db.execute("SELECT room_id FROM rooms WHERE expires_at < ?", (expiry,))]
    for room_id in ids:
        db.execute("DELETE FROM messages WHERE room_id=?", (room_id,)); db.execute("DELETE FROM room_members WHERE room_id=?", (room_id,)); db.execute("DELETE FROM rooms WHERE room_id=?", (room_id,))

class AppHandler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs): super().__init__(*args,directory=str(BASE_DIR),**kwargs)
    def log_message(self, format: str, *args) -> None:
        logging.info(format, *args)
    def send_json(self,data:object,status:int=200) -> None:
        body=json.dumps(data,ensure_ascii=False).encode(); self.send_response(status); self.send_header("Content-Type","application/json; charset=utf-8"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def read_json(self) -> dict:
        try: return json.loads(self.rfile.read(int(self.headers.get("Content-Length","0"))).decode())
        except (ValueError,json.JSONDecodeError): raise ValueError("資料格式不正確")
    def do_GET(self) -> None:
        parsed=urlparse(self.path); path=parsed.path; query=parse_qs(parsed.query)
        if path=="/api/history":
            user=query.get("user",[""])[0]
            with get_db() as db: rows=db.execute("SELECT id,emotion,score AS valence,arousal,stress_source,risk_alert,created_at FROM entries WHERE user_id=? ORDER BY id DESC LIMIT 30",(user,)).fetchall()
            self.send_json([dict(r) for r in reversed(rows)]); return
        if path=="/api/room":
            room,user=query.get("room",[""])[0],query.get("user",[""])[0]
            with get_db() as db:
                clean_rooms(db); membership=db.execute("SELECT nickname FROM room_members WHERE room_id=? AND user_id=?",(room,user)).fetchone()
                if not membership: self.send_json({"detail":"找不到聊天室"},404); return
                members=[dict(r) for r in db.execute("SELECT nickname FROM room_members WHERE room_id=?",(room,))]
                messages=[dict(r) for r in db.execute("SELECT m.id,m.body,m.created_at,rm.nickname FROM messages m JOIN room_members rm ON m.room_id=rm.room_id AND m.user_id=rm.user_id WHERE m.room_id=? ORDER BY m.id",(room,))]
            self.send_json({"room_id":room,"nickname":membership[0],"members":members,"messages":messages}); return
        if path=="/": self.path="/static/index.html"
        super().do_GET()
    def do_POST(self) -> None:
        path=urlparse(self.path).path
        try: data=self.read_json()
        except ValueError as e: self.send_json({"detail":str(e)},400); return
        if path=="/api/profile":
            user=str(data.get("user_id","")).strip()[:36]; name=str(data.get("display_name","")).strip()[:30]; school=str(data.get("school_id","")).strip()[:60]; consent=bool(data.get("consent"))
            if not user or not name or not school or not consent: self.send_json({"detail":"請填寫名稱、學校並同意本機資料說明。"},400); return
            with get_db() as db: db.execute("INSERT INTO profiles VALUES (?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET display_name=excluded.display_name,school_id=excluded.school_id,consent=excluded.consent,updated_at=excluded.updated_at",(user,name,school,int(consent),iso()))
            self.send_json({"ok":True}); return
        if path=="/api/analyze":
            user=str(data.get("user_id","")).strip()[:36]; text=str(data.get("text","")).strip(); source=data.get("selected_stress_source")
            if not user or not text or len(text)>5000: self.send_json({"detail":"請輸入 1 至 5000 字內容。"},400); return
            result=analyze_text(text,str(source) if source else None); created=iso()
            with get_db() as db: db.execute("INSERT INTO entries (text,emotion,score,stress_source,risk_alert,created_at,user_id,arousal) VALUES (?,?,?,?,?,?,?,?)",(text,result['emotion'],result['valence'],result['stress_source'],int(result['risk_alert']),created,user,result['arousal']))
            self.send_json(result|{"created_at":created},201); return
        if path=="/api/companion":
            text=str(data.get("text","")).strip(); source=str(data.get("stress_source","")).strip(); analysis=analyze_text(text,source or None)
            if analysis["risk_alert"]: self.send_json(crisis_payload()); return
            prompt = "先跟著呼吸四拍、吐氣六拍。" if analysis["arousal"]>.35 else analysis["guide"]["tip"]
            self.send_json({"risk_alert":False,"message":f"喵，我正在聽。{analysis['quadrant']['prompt']} 如果願意，告訴我此刻最讓你卡住的一件小事。","guide":analysis["guide"],"quadrant":analysis["quadrant"]}); return
        if path=="/api/shelter/join":
            user=str(data.get("user_id","")).strip()
            with get_db() as db:
                clean_rooms(db); profile=db.execute("SELECT school_id FROM profiles WHERE user_id=?",(user,)).fetchone(); entry=db.execute("SELECT score AS valence,arousal,stress_source,risk_alert FROM entries WHERE user_id=? ORDER BY id DESC LIMIT 1",(user,)).fetchone()
                if not profile or not entry: self.send_json({"detail":"請先完成個人設定並送出一篇日記。"},400); return
                if entry['risk_alert']: self.send_json(crisis_payload()); return
                if entry['valence']>=-.3:
                    quadrant=quadrant_for(entry['valence'],entry['arousal'])
                    self.send_json({"mode":"rest","message":f"你目前相對穩定，適合先照顧自己的節奏。{quadrant['prompt']}","quadrant":quadrant}); return
                candidates=[r[0] for r in db.execute("SELECT user_id FROM waiting_pool WHERE school_id=? AND stress_source=? AND user_id<>?",(profile['school_id'],entry['stress_source'],user))]
                if len(candidates)>=2:
                    room="shelter-"+secrets.token_hex(4); members=candidates[:2]+[user]
                    db.execute("INSERT INTO rooms VALUES (?,?,?,?,?)",(room,profile['school_id'],entry['stress_source'],iso(),(now()+timedelta(hours=24)).isoformat()))
                    for i,uid in enumerate(members): db.execute("INSERT INTO room_members VALUES (?,?,?)",(room,uid,NICKNAMES[i%len(NICKNAMES)])); db.execute("DELETE FROM waiting_pool WHERE user_id=?",(uid,))
                    self.send_json({"mode":"group","room_id":room,"message":"找到三位同樣在努力的人。聊天室將在 24 小時後自動刪除。"}); return
                db.execute("INSERT INTO waiting_pool VALUES (?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET school_id=excluded.school_id,stress_source=excluded.stress_source,joined_at=excluded.joined_at",(user,profile['school_id'],entry['stress_source'],iso()))
            guide=RAG_GUIDES.get(entry['stress_source'],RAG_GUIDES['個人生活']); quadrant=quadrant_for(entry['valence'],entry['arousal'])
            self.send_json({"mode":"ai","message":f"喵，現在先由我陪你。你屬於「{quadrant['label']}」狀態，先試試：{quadrant['prompt']}","guide":guide,"quadrant":quadrant,"waiting":True}); return
        if path=="/api/room/message":
            room=str(data.get("room_id","")).strip(); user=str(data.get("user_id","")).strip(); body=str(data.get("body","")).strip()
            if not room or not user or not body or len(body)>500: self.send_json({"detail":"訊息需介於 1 至 500 字。"},400); return
            if any(re.search(p,body,re.I) for p in TOXIC_PATTERNS): self.send_json({"blocked":True,"message":"這則訊息可能造成傷害，未送出。若你正在危險中，請立即尋求可信任的人或緊急資源協助。"},422); return
            with get_db() as db:
                if not db.execute("SELECT 1 FROM room_members WHERE room_id=? AND user_id=?",(room,user)).fetchone(): self.send_json({"detail":"沒有此聊天室權限。"},403); return
                db.execute("INSERT INTO messages (room_id,user_id,body,created_at) VALUES (?,?,?,?)",(room,user,body,iso()))
            self.send_json({"ok":True},201); return
        self.send_error(HTTPStatus.NOT_FOUND)
    def do_DELETE(self) -> None:
        if urlparse(self.path).path!="/api/history": self.send_error(404); return
        user=parse_qs(urlparse(self.path).query).get("user",[""])[0]
        with get_db() as db: db.execute("DELETE FROM entries WHERE user_id=?",(user,))
        self.send_json({"ok":True})

if __name__=="__main__":
    class AppServer(ThreadingHTTPServer):
        allow_reuse_address = False
        daemon_threads = True
    init_db(); logging.info("Server starting at http://127.0.0.1:8000"); print("學術共鳴防空洞：http://127.0.0.1:8000")
    try: AppServer(("127.0.0.1",8000),AppHandler).serve_forever()
    except KeyboardInterrupt: print("\n伺服器已停止。")
