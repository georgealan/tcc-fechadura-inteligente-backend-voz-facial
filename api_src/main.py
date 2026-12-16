import hashlib
import hmac
import io
import os
import re
import secrets
import string
import uuid
from datetime import date, datetime, timedelta
from typing import Optional
from urllib.parse import quote

import cv2
import jwt
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor
import soundfile as sf
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis
from kokoro_onnx import Kokoro
from numpy.linalg import norm
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

# Firebase Admin (opcional até você colocar o serviceAccountKey.json na pasta api_src)
try:
    import firebase_admin
    from firebase_admin import credentials, messaging
    FIREBASE_LIB_DISPONIVEL = True
except ImportError:
    FIREBASE_LIB_DISPONIVEL = False


# ==========================================
# CONFIGURAÇÕES E CONSTANTES
# ==========================================
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://admin:senha_tcc123@db_postgres:5432/fechadura_db")
JWT_SECRET = os.getenv("JWT_SECRET", "chave_dev_tcc_fechadura_trocar_em_producao")
JWT_ALGORITHM = "HS256"
JWT_EXPIRA_DIAS = 30

MEDIA_DIR = "midia"
FOTOS_ACESSOS_DIR = os.path.join(MEDIA_DIR, "acessos")
FOTOS_PERFIS_DIR = os.path.join(MEDIA_DIR, "perfis")
os.makedirs(FOTOS_ACESSOS_DIR, exist_ok=True)
os.makedirs(FOTOS_PERFIS_DIR, exist_ok=True)

MODEL_PATH = "kokoro-v1.0.onnx"
VOICES_PATH = "voices-v1.0.bin"
VOZ_PADRAO = "af_sky"
FIREBASE_CRED_PATH = os.getenv("FIREBASE_CRED_PATH", "serviceAccountKey.json")

ROLES_VALIDAS = {"DONO", "DONO_DEMO", "PARENTE", "VISITANTE"}
ROLES_COM_RELATORIO = {"DONO", "DONO_DEMO", "PARENTE"}
ROLES_COM_NOTIFICACAO = ("DONO", "DONO_DEMO", "PARENTE")
ROLES_DESARME_ALARME = {"DONO", "DONO_DEMO", "PARENTE"}
COOLDOWN_ABERTURA_REMOTA_S = 5

app = FastAPI(title="TCC Fechadura IA - Visão, Voz, Auth e FCM")

# Libera requisições do App Capacitor (Android/iOS) e do Vite Web/PWA
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Fechadura-Status", "X-Fechadura-Nome"],
)

# Expõe as fotos salvas para o App exibir nos relatórios e cartões de perfil
app.mount("/midia", StaticFiles(directory=MEDIA_DIR), name="midia")

security = HTTPBearer(auto_error=False)
firebase_ativo = False


# ==========================================
# INICIALIZAÇÃO DE IA (INSIGHTFACE + KOKORO)
# ==========================================
face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0, det_size=(640, 640))

if not os.path.exists(MODEL_PATH) or not os.path.exists(VOICES_PATH):
    raise FileNotFoundError("Modelos do Kokoro não encontrados na pasta api_src!")

kokoro = Kokoro(MODEL_PATH, VOICES_PATH)


def inicializar_firebase():
    global firebase_ativo
    if not FIREBASE_LIB_DISPONIVEL:
        print("[FCM] Biblioteca firebase-admin não instalada. Push desativado.")
        return
    if not os.path.exists(FIREBASE_CRED_PATH):
        print(f"[FCM] '{FIREBASE_CRED_PATH}' não encontrado. Push em modo simulado (log apenas).")
        return
    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate(FIREBASE_CRED_PATH)
            firebase_admin.initialize_app(cred)
        firebase_ativo = True
        print("[FCM] Firebase Cloud Messaging inicializado com sucesso!")
    except Exception as exc:
        print(f"[FCM] Erro ao inicializar Firebase: {exc}")


# ==========================================
# BANCO DE DADOS E MIGRAÇÕES SEGURAS
# ==========================================
def get_db_connection():
    return psycopg2.connect(DATABASE_URL)


@app.on_event("startup")
def startup_event():
    inicializar_firebase()
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # 1. Tabela de usuários (compatível com registros antigos já salvos)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS usuarios (
                    id SERIAL PRIMARY KEY,
                    nome VARCHAR(255) NOT NULL,
                    vetor_facial BYTEA NOT NULL
                )
            """)
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS ultimo_acesso DATE;")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS saudacao_customizada VARCHAR(150);")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS genero VARCHAR(1) DEFAULT 'M';")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS email VARCHAR(255);")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS telefone VARCHAR(30);")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS data_nascimento DATE;")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS pin_fechadura_hash VARCHAR(64);")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS role VARCHAR(20) NOT NULL DEFAULT 'VISITANTE';")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS foto_perfil_url TEXT;")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS valido_de TIMESTAMP;")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS valido_ate TIMESTAMP;")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS ativo BOOLEAN NOT NULL DEFAULT TRUE;")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS eh_demo BOOLEAN NOT NULL DEFAULT FALSE;")
            cur.execute("ALTER TABLE usuarios ADD COLUMN IF NOT EXISTS criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP;")

            cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_usuarios_email_unique ON usuarios (LOWER(email)) WHERE email IS NOT NULL;")
            cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_usuarios_pin_unique ON usuarios (pin_fechadura_hash) WHERE pin_fechadura_hash IS NOT NULL;")

            # 2. Tabela de códigos de convite
            cur.execute("""
                CREATE TABLE IF NOT EXISTS codigos_convite (
                    id SERIAL PRIMARY KEY,
                    codigo VARCHAR(32) UNIQUE NOT NULL,
                    role VARCHAR(20) NOT NULL,
                    uso_unico BOOLEAN NOT NULL DEFAULT TRUE,
                    eh_demo BOOLEAN NOT NULL DEFAULT FALSE,
                    valido_de TIMESTAMP,
                    valido_ate TIMESTAMP,
                    ativo BOOLEAN NOT NULL DEFAULT TRUE,
                    usos_realizados INTEGER NOT NULL DEFAULT 0,
                    criado_por INTEGER REFERENCES usuarios(id) ON DELETE SET NULL,
                    criado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # 3. Histórico de acessos e eventos
            cur.execute("""
                CREATE TABLE IF NOT EXISTS historico_acessos (
                    id SERIAL PRIMARY KEY,
                    usuario_id INTEGER REFERENCES usuarios(id) ON DELETE SET NULL,
                    nome_registrado VARCHAR(255) NOT NULL,
                    role_registrada VARCHAR(20),
                    tipo_evento VARCHAR(40) NOT NULL,
                    autorizado BOOLEAN NOT NULL DEFAULT FALSE,
                    confianca REAL,
                    detalhes TEXT,
                    foto_url TEXT,
                    ocorrido_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_historico_ocorrido ON historico_acessos (ocorrido_em DESC);")

            # 4. Dispositivos FCM
            cur.execute("""
                CREATE TABLE IF NOT EXISTS dispositivos_fcm (
                    id SERIAL PRIMARY KEY,
                    usuario_id INTEGER NOT NULL REFERENCES usuarios(id) ON DELETE CASCADE,
                    fcm_token TEXT UNIQUE NOT NULL,
                    plataforma VARCHAR(20) DEFAULT 'android',
                    atualizado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # 5. Fila de comandos remotos para o ESP32-S3
            cur.execute("""
                CREATE TABLE IF NOT EXISTS comandos_esp32 (
                    id SERIAL PRIMARY KEY,
                    comando VARCHAR(32) NOT NULL,
                    usuario_id INTEGER REFERENCES usuarios(id) ON DELETE SET NULL,
                    nome_usuario VARCHAR(255),
                    executado BOOLEAN NOT NULL DEFAULT FALSE,
                    criado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    executado_em TIMESTAMP
                )
            """)

            # 6. Configurações globais do sistema
            cur.execute("""
                CREATE TABLE IF NOT EXISTS configuracoes_sistema (
                    chave VARCHAR(64) PRIMARY KEY,
                    valor TEXT NOT NULL,
                    atualizado_em TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Configurações padrão
            configs_padrao = [
                ("pausar_remoto_demo", "false"),
                ("limiar_facial", "0.50"),
                ("ultimo_remoto_iso", "2000-01-01T00:00:00"),
            ]
            for chave, valor in configs_padrao:
                cur.execute(
                    """
                    INSERT INTO configuracoes_sistema (chave, valor, atualizado_em)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (chave) DO NOTHING
                    """,
                    (chave, valor, datetime.now()),
                )

            # Cria convite inicial de DONO real se ainda não houver nenhum DONO cadastrado
            cur.execute("SELECT COUNT(*) FROM usuarios WHERE role = 'DONO'")
            qtd_donos = cur.fetchone()[0]
            if qtd_donos == 0:
                cur.execute(
                    """
                    INSERT INTO codigos_convite (codigo, role, uso_unico, eh_demo, ativo, criado_em)
                    VALUES ('DONO2026', 'DONO', TRUE, FALSE, TRUE, %s)
                    ON CONFLICT (codigo) DO NOTHING
                    """,
                    (datetime.now(),),
                )

            # Convites multiuso para a apresentação no estande do SENAI
            convites_demo = [
                ("SENAI1", "DONO_DEMO"),
                ("SENAI2", "PARENTE"),
                ("SENAI3", "VISITANTE"),
            ]
            for codigo, role in convites_demo:
                cur.execute(
                    """
                    INSERT INTO codigos_convite (codigo, role, uso_unico, eh_demo, ativo, criado_em)
                    VALUES (%s, %s, FALSE, TRUE, TRUE, %s)
                    ON CONFLICT (codigo) DO NOTHING
                    """,
                    (codigo, role, datetime.now()),
                )

        conn.commit()
        print("[DB] Esquema completo da fechadura pronto! Convites demo: SENAI1, SENAI2, SENAI3 (e DONO2026 se sem Dono).")
    finally:
        conn.close()


# ==========================================
# UTILITÁRIOS (SEGURANÇA, IMAGEM, VOZ, FCM)
# ==========================================
def hash_pin(pin: str) -> str:
    return hmac.new(JWT_SECRET.encode("utf-8"), pin.encode("utf-8"), hashlib.sha256).hexdigest()


def validar_formato_pin(pin: str) -> str:
    pin_limpo = pin.strip()
    if not re.fullmatch(r"\d{4,6}", pin_limpo):
        raise HTTPException(
            status_code=400,
            detail="O PIN deve conter entre 4 e 6 dígitos numéricos (compatível com o teclado da fechadura).",
        )
    return pin_limpo


def gerar_jwt(usuario_id: int, role: str) -> str:
    payload = {
        "sub": str(usuario_id),
        "role": role,
        "exp": datetime.utcnow() + timedelta(days=JWT_EXPIRA_DIAS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decodificar_imagem_com_exif(contents: bytes) -> Optional[np.ndarray]:
    """Decodifica imagem respeitando orientação EXIF de celulares e retorna BGR (OpenCV)."""
    try:
        pil_img = Image.open(io.BytesIO(contents))
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        # Reduz imagens gigantes de câmera de celular para acelerar o InsightFace
        if max(pil_img.size) > 1280:
            pil_img.thumbnail((1280, 1280))
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        nparr = np.frombuffer(contents, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def salvar_imagem_midia(img_bgr: np.ndarray, subpasta: str, prefixo: str) -> str:
    nome_arq = f"{prefixo}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    pasta_destino = os.path.join(MEDIA_DIR, subpasta)
    os.makedirs(pasta_destino, exist_ok=True)
    caminho_fisico = os.path.join(pasta_destino, nome_arq)
    cv2.imwrite(caminho_fisico, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return f"/midia/{subpasta}/{nome_arq}"


def calcular_similaridade(vetor1: np.ndarray, vetor2: np.ndarray) -> float:
    return float(np.dot(vetor1, vetor2) / (norm(vetor1) * norm(vetor2)))


def sintetizar_wav_memoria(texto: str, voz: str = VOZ_PADRAO) -> bytes:
    samples, sample_rate = kokoro.create(texto, voice=voz, speed=1.0, lang="pt-br")
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def obter_config(cur, chave: str, padrao: str) -> str:
    cur.execute("SELECT valor FROM configuracoes_sistema WHERE chave = %s", (chave,))
    row = cur.fetchone()
    if not row:
        return padrao
    return row["valor"] if isinstance(row, dict) else row[0]


def definir_config(cur, chave: str, valor: str):
    cur.execute(
        """
        INSERT INTO configuracoes_sistema (chave, valor, atualizado_em)
        VALUES (%s, %s, %s)
        ON CONFLICT (chave) DO UPDATE SET valor = EXCLUDED.valor, atualizado_em = EXCLUDED.atualizado_em
        """,
        (chave, valor, datetime.now()),
    )


def usuario_esta_valido_agora(usuario: dict) -> tuple[bool, str]:
    if not usuario.get("ativo", True):
        return False, "Cadastro desativado."

    if usuario.get("role") == "VISITANTE":
        agora = datetime.now()
        valido_de = usuario.get("valido_de")
        valido_ate = usuario.get("valido_ate")
        if valido_de and agora < valido_de:
            return False, f"Acesso permitido apenas a partir de {valido_de.strftime('%d/%m/%Y %H:%M')}."
        if valido_ate and agora > valido_ate:
            return False, f"Acesso expirado em {valido_ate.strftime('%d/%m/%Y %H:%M')}."

    return True, "Ativo"


def serializar_usuario(u: dict) -> dict:
    valido, motivo_status = usuario_esta_valido_agora(u)
    return {
        "id": u["id"],
        "nome": u["nome"],
        "email": u.get("email"),
        "telefone": u.get("telefone"),
        "data_nascimento": u["data_nascimento"].isoformat() if u.get("data_nascimento") else None,
        "genero": u.get("genero") or "M",
        "role": u.get("role") or "VISITANTE",
        "foto_perfil_url": u.get("foto_perfil_url"),
        "saudacao_customizada": u.get("saudacao_customizada"),
        "ultimo_acesso": u["ultimo_acesso"].isoformat() if u.get("ultimo_acesso") else None,
        "valido_de": u["valido_de"].isoformat() if u.get("valido_de") else None,
        "valido_ate": u["valido_ate"].isoformat() if u.get("valido_ate") else None,
        "ativo": bool(u.get("ativo", True)),
        "acesso_valido_agora": valido,
        "status_detalhe": motivo_status,
        "eh_demo": bool(u.get("eh_demo", False)),
        "criado_em": u["criado_em"].isoformat() if u.get("criado_em") else None,
    }


def registrar_historico(
    cur,
    *,
    usuario_id: Optional[int],
    nome_registrado: str,
    role_registrada: Optional[str],
    tipo_evento: str,
    autorizado: bool,
    confianca: Optional[float] = None,
    detalhes: Optional[str] = None,
    foto_url: Optional[str] = None,
):
    cur.execute(
        """
        INSERT INTO historico_acessos
            (usuario_id, nome_registrado, role_registrada, tipo_evento, autorizado, confianca, detalhes, foto_url, ocorrido_em)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            usuario_id,
            nome_registrado,
            role_registrada,
            tipo_evento,
            autorizado,
            confianca,
            detalhes,
            foto_url,
            datetime.now(),
        ),
    )


def enviar_notificacao_fcm(titulo: str, corpo: str, tipo_evento: str, foto_url: Optional[str] = None):
    """Disparada em BackgroundTasks para nunca atrasar a abertura da fechadura."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.fcm_token
                FROM dispositivos_fcm d
                INNER JOIN usuarios u ON u.id = d.usuario_id
                WHERE u.ativo = TRUE AND u.role IN %s
                """,
                (ROLES_COM_NOTIFICACAO,),
            )
            tokens = [row[0] for row in cur.fetchall()]
    finally:
        conn.close()

    if not tokens:
        print(f"[FCM] Nenhum dispositivo cadastrado para receber: {titulo} - {corpo}")
        return

    if not firebase_ativo:
        print(f"[FCM SIMULADO -> {len(tokens)} aparelho(s)] {titulo}: {corpo} (evento={tipo_evento})")
        return

    dados_extras = {
        "tipo_evento": str(tipo_evento),
        "foto_url": str(foto_url or ""),
        "horario": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
    }

    mensagem = messaging.MulticastMessage(
        notification=messaging.Notification(title=titulo, body=corpo),
        data=dados_extras,
        android=messaging.AndroidConfig(
            priority="high",
            notification=messaging.AndroidNotification(sound="default"),
        ),
        tokens=tokens,
    )

    try:
        resposta = messaging.send_each_for_multicast(mensagem)
        print(f"[FCM] Enviado: {resposta.success_count} sucesso(s), {resposta.failure_count} falha(s).")

        # Remove tokens expirados/desinstalados automaticamente
        tokens_invalidos = []
        for idx, resp in enumerate(resposta.responses):
            if not resp.success and resp.exception is not None:
                codigo_erro = getattr(resp.exception, "code", "")
                if "registration-token-not-registered" in str(resp.exception).lower() or codigo_erro == "UNREGISTERED":
                    tokens_invalidos.append(tokens[idx])

        if tokens_invalidos:
            conn_clean = get_db_connection()
            try:
                with conn_clean.cursor() as cur:
                    cur.execute("DELETE FROM dispositivos_fcm WHERE fcm_token = ANY(%s)", (tokens_invalidos,))
                conn_clean.commit()
            finally:
                conn_clean.close()
    except Exception as exc:
        print(f"[FCM] Erro no envio multicast: {exc}")


# ==========================================
# DEPENDÊNCIA DE AUTENTICAÇÃO (JWT)
# ==========================================
def obter_usuario_logado(
    credentials_http: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> dict:
    if credentials_http is None or credentials_http.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Token de autenticação ausente.")

    try:
        payload = jwt.decode(credentials_http.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_id = int(payload["sub"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Sessão expirada. Faça login novamente.")
    except Exception:
        raise HTTPException(status_code=401, detail="Token inválido.")

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM usuarios WHERE id = %s", (user_id,))
            usuario = cur.fetchone()
    finally:
        conn.close()

    if not usuario or not usuario.get("ativo", True):
        raise HTTPException(status_code=401, detail="Usuário não encontrado ou desativado.")
    return dict(usuario)


def exigir_roles(*roles_permitidas: str):
    def _checar(usuario: dict = Depends(obter_usuario_logado)) -> dict:
        if usuario["role"] not in roles_permitidas:
            raise HTTPException(status_code=403, detail="Você não tem permissão para esta ação.")
        return usuario
    return _checar


# ==========================================
# MODELOS PYDANTIC (JSON)
# ==========================================
class LoginRequest(BaseModel):
    email: str
    pin: str


class CriarConviteRequest(BaseModel):
    role: str = Field(..., description="DONO_DEMO, PARENTE ou VISITANTE")
    uso_unico: bool = True
    codigo_customizado: Optional[str] = None
    valido_de: Optional[datetime] = None
    valido_ate: Optional[datetime] = None


class SaudacaoRequest(BaseModel):
    saudacao_customizada: Optional[str] = Field(None, max_length=120)


class ValidadeRequest(BaseModel):
    valido_de: Optional[datetime] = None
    valido_ate: Optional[datetime] = None
    ativo: Optional[bool] = None


class FcmTokenRequest(BaseModel):
    fcm_token: str = Field(..., min_length=10)
    plataforma: str = "android"


class AdminConfigRequest(BaseModel):
    pausar_remoto_demo: Optional[bool] = None
    limiar_facial: Optional[float] = Field(None, ge=0.25, le=0.85)


class ValidarPinRequest(BaseModel):
    pin: str
    desarmar_alarme: bool = False


# ==========================================
# 1. ROTAS DE CONVITES E AUTENTICAÇÃO (APP)
# ==========================================
@app.get("/convites/validar/{codigo}")
def validar_convite(codigo: str):
    cod = codigo.strip().upper()
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM codigos_convite WHERE UPPER(codigo) = %s", (cod,))
            conv = cur.fetchone()
    finally:
        conn.close()

    if not conv or not conv["ativo"] or (conv["uso_unico"] and conv["usos_realizados"] >= 1):
        raise HTTPException(status_code=404, detail="Código de convite inválido, expirado ou já utilizado.")

    return {
        "valido": True,
        "codigo": conv["codigo"],
        "role": conv["role"],
        "eh_demo": bool(conv["eh_demo"]),
        "permite_escolher_validade_demo": bool(conv["eh_demo"] and conv["role"] == "VISITANTE"),
        "valido_de": conv["valido_de"].isoformat() if conv["valido_de"] else None,
        "valido_ate": conv["valido_ate"].isoformat() if conv["valido_ate"] else None,
    }


@app.post("/auth/cadastrar")
async def cadastrar_via_convite(
    codigo_convite: str = Form(...),
    nome: str = Form(...),
    email: str = Form(...),
    telefone: str = Form(""),
    data_nascimento: Optional[str] = Form(None, description="Formato YYYY-MM-DD"),
    genero: str = Form("M", description="M ou F"),
    pin: str = Form(..., description="4 a 6 dígitos numéricos"),
    validade_minutos: Optional[int] = Form(None, description="Opcional para Visitante Demo SENAI (ex: 5, 30, 120)"),
    imagem: UploadFile = File(...),
):
    cod = codigo_convite.strip().upper()
    nome_limpo = nome.strip()
    email_limpo = email.strip().lower()
    genero_limpo = "F" if genero.strip().upper() == "F" else "M"
    pin_limpo = validar_formato_pin(pin)
    pin_h = hash_pin(pin_limpo)

    if len(nome_limpo) < 2:
        raise HTTPException(status_code=400, detail="Informe o nome completo.")
    if "@" not in email_limpo:
        raise HTTPException(status_code=400, detail="Informe um e-mail válido.")

    dt_nasc: Optional[date] = None
    if data_nascimento and data_nascimento.strip():
        try:
            dt_nasc = date.fromisoformat(data_nascimento.strip())
        except ValueError:
            raise HTTPException(status_code=400, detail="Data de nascimento inválida. Use YYYY-MM-DD.")

    # Processa imagem e extrai embedding facial antes de abrir transação no banco
    contents = await imagem.read()
    img_cv2 = decodificar_imagem_com_exif(contents)
    if img_cv2 is None:
        raise HTTPException(status_code=400, detail="Não foi possível ler a foto enviada.")

    rostos = face_app.get(img_cv2)
    if len(rostos) == 0:
        raise HTTPException(
            status_code=400,
            detail="Nenhum rosto detectado. Tire uma selfie de frente em um local bem iluminado.",
        )
    if len(rostos) > 1:
        raise HTTPException(
            status_code=400,
            detail="Mais de um rosto detectado na foto. Tire a foto sozinho(a).",
        )

    vetor_bytes = rostos[0].embedding.tobytes()

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM codigos_convite WHERE UPPER(codigo) = %s FOR UPDATE", (cod,))
            conv = cur.fetchone()
            if not conv or not conv["ativo"] or (conv["uso_unico"] and conv["usos_realizados"] >= 1):
                raise HTTPException(status_code=400, detail="Código de convite inválido ou já utilizado.")

            cur.execute("SELECT id FROM usuarios WHERE LOWER(email) = %s", (email_limpo,))
            if cur.fetchone():
                raise HTTPException(status_code=409, detail="Este e-mail já está cadastrado.")

            cur.execute("SELECT id FROM usuarios WHERE pin_fechadura_hash = %s", (pin_h,))
            if cur.fetchone():
                raise HTTPException(
                    status_code=409,
                    detail="Este PIN já está em uso na fechadura. Escolha outra combinação numérica.",
                )

            # Define validade para VISITANTE
            role_final = conv["role"]
            eh_demo = bool(conv["eh_demo"])
            valido_de = conv["valido_de"]
            valido_ate = conv["valido_ate"]

            if role_final == "VISITANTE":
                agora = datetime.now()
                if eh_demo and validade_minutos is not None:
                    minutos = max(1, min(validade_minutos, 1440))
                    valido_de = agora
                    valido_ate = agora + timedelta(minutes=minutos)
                else:
                    if valido_de is None:
                        valido_de = agora
                    if valido_ate is None:
                        valido_ate = agora + timedelta(hours=24)

            foto_perfil_url = salvar_imagem_midia(img_cv2, "perfis", "perfil")

            cur.execute(
                """
                INSERT INTO usuarios
                    (nome, email, telefone, data_nascimento, genero, pin_fechadura_hash,
                     role, vetor_facial, foto_perfil_url, valido_de, valido_ate, ativo, eh_demo, criado_em)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, %s, %s)
                RETURNING *
                """,
                (
                    nome_limpo,
                    email_limpo,
                    telefone.strip(),
                    dt_nasc,
                    genero_limpo,
                    pin_h,
                    role_final,
                    vetor_bytes,
                    foto_perfil_url,
                    valido_de,
                    valido_ate,
                    eh_demo,
                    datetime.now(),
                ),
            )
            novo_usuario = dict(cur.fetchone())

            # Atualiza contador/status do convite
            novo_ativo = False if conv["uso_unico"] else True
            cur.execute(
                """
                UPDATE codigos_convite
                SET usos_realizados = usos_realizados + 1, ativo = %s
                WHERE id = %s
                """,
                (novo_ativo, conv["id"]),
            )

        conn.commit()
    finally:
        conn.close()

    token = gerar_jwt(novo_usuario["id"], novo_usuario["role"])
    return {
        "status": "sucesso",
        "access_token": token,
        "token_type": "bearer",
        "usuario": serializar_usuario(novo_usuario),
    }


@app.post("/auth/login")
def login(body: LoginRequest):
    email_limpo = body.email.strip().lower()
    pin_h = hash_pin(body.pin.strip())

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM usuarios WHERE LOWER(email) = %s AND pin_fechadura_hash = %s",
                (email_limpo, pin_h),
            )
            usuario = cur.fetchone()
    finally:
        conn.close()

    if not usuario:
        raise HTTPException(status_code=401, detail="E-mail ou PIN incorretos.")
    if not usuario.get("ativo", True):
        raise HTTPException(status_code=403, detail="Seu acesso foi desativado pelo proprietário.")

    token = gerar_jwt(usuario["id"], usuario["role"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "usuario": serializar_usuario(dict(usuario)),
    }


@app.get("/me")
def meu_perfil(usuario: dict = Depends(obter_usuario_logado)):
    return serializar_usuario(usuario)


@app.put("/me/saudacao")
def atualizar_minha_saudacao(
    body: SaudacaoRequest,
    usuario: dict = Depends(exigir_roles("DONO", "DONO_DEMO")),
):
    texto = body.saudacao_customizada.strip() if body.saudacao_customizada else None
    if texto == "":
        texto = None

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE usuarios SET saudacao_customizada = %s WHERE id = %s", (texto, usuario["id"]))
        conn.commit()
    finally:
        conn.close()

    return {"status": "sucesso", "saudacao_customizada": texto}


# ==========================================
# 2. GESTÃO DE USUÁRIOS, CONVITES E ADMIN
# ==========================================
@app.get("/usuarios")
def listar_usuarios(usuario: dict = Depends(exigir_roles("DONO", "DONO_DEMO", "PARENTE"))):
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM usuarios ORDER BY criado_em DESC, id DESC")
            rows = cur.fetchall()
    finally:
        conn.close()
    return [serializar_usuario(dict(r)) for r in rows]


@app.put("/usuarios/{usuario_id}/saudacao")
def atualizar_saudacao_usuario(
    usuario_id: int,
    body: SaudacaoRequest,
    _dono: dict = Depends(exigir_roles("DONO")),
):
    texto = body.saudacao_customizada.strip() if body.saudacao_customizada else None
    if texto == "":
        texto = None

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE usuarios SET saudacao_customizada = %s WHERE id = %s RETURNING id", (texto, usuario_id))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Usuário não encontrado.")
        conn.commit()
    finally:
        conn.close()

    return {"status": "sucesso", "usuario_id": usuario_id, "saudacao_customizada": texto}


@app.patch("/usuarios/{usuario_id}/validade")
def atualizar_validade_visitante(
    usuario_id: int,
    body: ValidadeRequest,
    operador: dict = Depends(exigir_roles("DONO", "PARENTE")),
):
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM usuarios WHERE id = %s", (usuario_id,))
            alvo = cur.fetchone()
            if not alvo:
                raise HTTPException(status_code=404, detail="Usuário não encontrado.")

            if operador["role"] == "PARENTE" and alvo["role"] != "VISITANTE":
                raise HTTPException(status_code=403, detail="Parentes só podem alterar validade de Visitantes.")

            novo_de = body.valido_de if body.valido_de is not None else alvo["valido_de"]
            novo_ate = body.valido_ate if body.valido_ate is not None else alvo["valido_ate"]
            novo_ativo = body.ativo if body.ativo is not None else alvo["ativo"]

            cur.execute(
                """
                UPDATE usuarios
                SET valido_de = %s, valido_ate = %s, ativo = %s
                WHERE id = %s
                RETURNING *
                """,
                (novo_de, novo_ate, novo_ativo, usuario_id),
            )
            atualizado = dict(cur.fetchone())
        conn.commit()
    finally:
        conn.close()

    return serializar_usuario(atualizado)


@app.delete("/usuarios/{usuario_id}")
def deletar_usuario(usuario_id: int, dono: dict = Depends(exigir_roles("DONO"))):
    if usuario_id == dono["id"]:
        raise HTTPException(status_code=400, detail="Você não pode deletar a própria conta de Dono.")

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM usuarios WHERE id = %s RETURNING id", (usuario_id,))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Usuário não encontrado.")
        conn.commit()
    finally:
        conn.close()

    return {"status": "sucesso", "mensagem": "Usuário removido com sucesso."}


@app.post("/convites")
def criar_convite(
    body: CriarConviteRequest,
    operador: dict = Depends(exigir_roles("DONO", "PARENTE")),
):
    role_alvo = body.role.strip().upper()
    if role_alvo not in {"DONO_DEMO", "PARENTE", "VISITANTE"}:
        raise HTTPException(status_code=400, detail="Role inválida para convite (use DONO_DEMO, PARENTE ou VISITANTE).")

    # Parente só pode convidar Visitante
    if operador["role"] == "PARENTE" and role_alvo != "VISITANTE":
        raise HTTPException(status_code=403, detail="Parentes só podem gerar convites para Visitantes.")

    if role_alvo == "VISITANTE" and body.valido_de and body.valido_ate and body.valido_ate <= body.valido_de:
        raise HTTPException(status_code=400, detail="A data final (valido_ate) deve ser posterior à inicial.")

    if body.codigo_customizado:
        codigo = re.sub(r"[^A-Z0-9_-]", "", body.codigo_customizado.strip().upper())
        if len(codigo) < 4:
            raise HTTPException(status_code=400, detail="Código customizado precisa ter ao menos 4 caracteres.")
    else:
        alfabeto = string.digits + "ABCDEFGHJKLMNPQRSTUVWXYZ"
        codigo = "".join(secrets.choice(alfabeto) for _ in range(6))

    uso_unico = True if operador["role"] == "PARENTE" else body.uso_unico

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT id FROM codigos_convite WHERE UPPER(codigo) = %s", (codigo,))
            if cur.fetchone():
                raise HTTPException(status_code=409, detail="Esse código de convite já existe.")

            cur.execute(
                """
                INSERT INTO codigos_convite
                    (codigo, role, uso_unico, eh_demo, valido_de, valido_ate, ativo, criado_por, criado_em)
                VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s, %s)
                RETURNING *
                """,
                (
                    codigo,
                    role_alvo,
                    uso_unico,
                    role_alvo == "DONO_DEMO",
                    body.valido_de,
                    body.valido_ate,
                    operador["id"],
                    datetime.now(),
                ),
            )
            convite = dict(cur.fetchone())
        conn.commit()
    finally:
        conn.close()

    return convite


@app.get("/convites")
def listar_convites(operador: dict = Depends(exigir_roles("DONO", "PARENTE"))):
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            if operador["role"] == "DONO":
                cur.execute("SELECT * FROM codigos_convite ORDER BY ativo DESC, criado_em DESC")
            else:
                cur.execute(
                    "SELECT * FROM codigos_convite WHERE criado_por = %s ORDER BY criado_em DESC",
                    (operador["id"],),
                )
            rows = cur.fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


@app.delete("/convites/{convite_id}")
def desativar_convite(convite_id: int, _dono: dict = Depends(exigir_roles("DONO"))):
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE codigos_convite SET ativo = FALSE WHERE id = %s RETURNING id", (convite_id,))
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Convite não encontrado.")
        conn.commit()
    finally:
        conn.close()
    return {"status": "sucesso", "mensagem": "Código de convite desativado."}


@app.get("/admin/config")
def obter_configs_admin(_dono: dict = Depends(exigir_roles("DONO"))):
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            pausar = obter_config(cur, "pausar_remoto_demo", "false") == "true"
            limiar = float(obter_config(cur, "limiar_facial", "0.50"))
    finally:
        conn.close()
    return {"pausar_remoto_demo": pausar, "limiar_facial": limiar}


@app.put("/admin/config")
def atualizar_configs_admin(body: AdminConfigRequest, _dono: dict = Depends(exigir_roles("DONO"))):
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            if body.pausar_remoto_demo is not None:
                definir_config(cur, "pausar_remoto_demo", "true" if body.pausar_remoto_demo else "false")
            if body.limiar_facial is not None:
                definir_config(cur, "limiar_facial", f"{body.limiar_facial:.2f}")
            pausar = obter_config(cur, "pausar_remoto_demo", "false") == "true"
            limiar = float(obter_config(cur, "limiar_facial", "0.50"))
        conn.commit()
    finally:
        conn.close()
    return {"pausar_remoto_demo": pausar, "limiar_facial": limiar}


@app.delete("/admin/limpar-demo")
def limpar_usuarios_demo(
    limpar_historico_demo: bool = Query(False),
    _dono: dict = Depends(exigir_roles("DONO")),
):
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            if limpar_historico_demo:
                cur.execute(
                    """
                    DELETE FROM historico_acessos
                    WHERE usuario_id IN (SELECT id FROM usuarios WHERE eh_demo = TRUE)
                    """
                )
            cur.execute("DELETE FROM usuarios WHERE eh_demo = TRUE RETURNING id")
            removidos = len(cur.fetchall())
        conn.commit()
    finally:
        conn.close()
    return {"status": "sucesso", "usuarios_demo_removidos": removidos}


# ==========================================
# 3. RELATÓRIOS, NOTIFICAÇÕES FCM E ABERTURA REMOTA
# ==========================================
@app.get("/historico")
def listar_historico(
    limite: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    tipo_evento: Optional[str] = Query(None),
    _usuario: dict = Depends(exigir_roles("DONO", "DONO_DEMO", "PARENTE")),
):
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            if tipo_evento:
                cur.execute(
                    """
                    SELECT * FROM historico_acessos
                    WHERE tipo_evento = %s
                    ORDER BY ocorrido_em DESC
                    LIMIT %s OFFSET %s
                    """,
                    (tipo_evento.upper(), limite, offset),
                )
            else:
                cur.execute(
                    """
                    SELECT * FROM historico_acessos
                    ORDER BY ocorrido_em DESC
                    LIMIT %s OFFSET %s
                    """,
                    (limite, offset),
                )
            itens = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    for item in itens:
        if item.get("ocorrido_em"):
            item["ocorrido_em"] = item["ocorrido_em"].isoformat()
    return itens


@app.post("/dispositivos/fcm")
def registrar_token_fcm(body: FcmTokenRequest, usuario: dict = Depends(obter_usuario_logado)):
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO dispositivos_fcm (usuario_id, fcm_token, plataforma, atualizado_em)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (fcm_token) DO UPDATE
                SET usuario_id = EXCLUDED.usuario_id,
                    plataforma = EXCLUDED.plataforma,
                    atualizado_em = EXCLUDED.atualizado_em
                """,
                (usuario["id"], body.fcm_token.strip(), body.plataforma.strip().lower(), datetime.now()),
            )
        conn.commit()
    finally:
        conn.close()
    return {"status": "sucesso", "mensagem": "Dispositivo registrado para notificações Push."}


@app.delete("/dispositivos/fcm")
def remover_token_fcm(body: FcmTokenRequest, usuario: dict = Depends(obter_usuario_logado)):
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM dispositivos_fcm WHERE fcm_token = %s AND usuario_id = %s",
                (body.fcm_token.strip(), usuario["id"]),
            )
        conn.commit()
    finally:
        conn.close()
    return {"status": "sucesso"}


@app.post("/porta/abrir")
def abrir_porta_remotamente(
    background_tasks: BackgroundTasks,
    usuario: dict = Depends(exigir_roles("DONO", "DONO_DEMO", "PARENTE")),
):
    agora = datetime.now()
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Bloqueia abertura remota de convidados da apresentação se o Dono ativar a pausa
            pausado = obter_config(cur, "pausar_remoto_demo", "false") == "true"
            if pausado and usuario.get("eh_demo", False):
                raise HTTPException(
                    status_code=423,
                    detail="Abertura remota para visitantes da demonstração está pausada pelo apresentador.",
                )

            # Cooldown global de 5 segundos contra cliques repetidos no estande
            ultimo_iso = obter_config(cur, "ultimo_remoto_iso", "2000-01-01T00:00:00")
            try:
                ultimo_dt = datetime.fromisoformat(ultimo_iso)
            except ValueError:
                ultimo_dt = datetime(2000, 1, 1)

            decorrido = (agora - ultimo_dt).total_seconds()
            if decorrido < COOLDOWN_ABERTURA_REMOTA_S:
                restante = int(COOLDOWN_ABERTURA_REMOTA_S - decorrido) + 1
                raise HTTPException(
                    status_code=429,
                    detail=f"Aguarde {restante}s antes de enviar outro comando de abertura.",
                )

            definir_config(cur, "ultimo_remoto_iso", agora.isoformat())

            cur.execute(
                """
                INSERT INTO comandos_esp32 (comando, usuario_id, nome_usuario, executado, criado_em)
                VALUES ('ABRIR_PORTA', %s, %s, FALSE, %s)
                """,
                (usuario["id"], usuario["nome"], agora),
            )

            registrar_historico(
                cur,
                usuario_id=usuario["id"],
                nome_registrado=usuario["nome"],
                role_registrada=usuario["role"],
                tipo_evento="ABERTURA_REMOTA",
                autorizado=True,
                detalhes="Porta destrancada remotamente pelo aplicativo.",
            )
        conn.commit()
    finally:
        conn.close()

    background_tasks.add_task(
        enviar_notificacao_fcm,
        "Porta aberta remotamente",
        f"{usuario['nome']} acionou a abertura remota pelo aplicativo.",
        "ABERTURA_REMOTA",
    )

    return {"status": "sucesso", "mensagem": "Comando de abertura enviado para a fechadura!"}


# ==========================================
# 4. ROTAS DO ESP32-S3 (FACIAL, PIN, COMANDOS, ALARME)
# ==========================================
@app.post("/reconhecer")
async def reconhecer_rosto(background_tasks: BackgroundTasks, imagem: UploadFile = File(...)):
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT id, nome, vetor_facial, ultimo_acesso, saudacao_customizada,
                       genero, role, valido_de, valido_ate, ativo
                FROM usuarios
                """
            )
            registos = cur.fetchall()
            limiar_confianca = float(obter_config(cur, "limiar_facial", "0.50"))

            if not registos:
                return JSONResponse(status_code=400, content={"erro": "Banco de dados vazio."})

            contents = await imagem.read()
            img_cv2 = decodificar_imagem_com_exif(contents)
            if img_cv2 is None:
                return JSONResponse(status_code=400, content={"erro": "Imagem JPEG inválida."})

            cv2.imwrite("debug_ultimo_frame.jpg", img_cv2)

            rostos = face_app.get(img_cv2)
            print(f"[IA] Frame: {img_cv2.shape[1]}x{img_cv2.shape[0]} | Rostos detectados: {len(rostos)}")
            if len(rostos) == 0:
                return JSONResponse(status_code=400, content={"erro": "Nenhum rosto detetado na campainha."})

            vetor_campainha = rostos[0].embedding
            melhor_match = None
            maior_confianca = 0.0

            for reg in registos:
                vetor_registado = np.frombuffer(reg["vetor_facial"], dtype=np.float32)
                confianca = calcular_similaridade(vetor_campainha, vetor_registado)
                if confianca > maior_confianca:
                    maior_confianca = confianca
                    melhor_match = dict(reg)

            nome_candidato = melhor_match["nome"] if melhor_match else "Nenhum"
            print(f"[IA] Melhor match: {nome_candidato} | Similaridade: {maior_confianca:.4f} (limiar: {limiar_confianca})")

            # Salva a foto da tentativa para exibir no relatório do app
            foto_url = salvar_imagem_midia(img_cv2, "acessos", "facial")

            # ------------------------------------------
            # CENÁRIO 1: ROSTO RECONHECIDO
            # ------------------------------------------
            if melhor_match and maior_confianca >= limiar_confianca:
                valido, motivo_invalidade = usuario_esta_valido_agora(melhor_match)
                nome_autorizado = melhor_match["nome"]

                # Subcenário 1A: Visitante expirado ou usuário desativado
                if not valido:
                    registrar_historico(
                        cur,
                        usuario_id=melhor_match["id"],
                        nome_registrado=nome_autorizado,
                        role_registrada=melhor_match["role"],
                        tipo_evento="FACIAL_EXPIRADO",
                        autorizado=False,
                        confianca=round(maior_confianca, 4),
                        detalhes=motivo_invalidade,
                        foto_url=foto_url,
                    )
                    conn.commit()

                    background_tasks.add_task(
                        enviar_notificacao_fcm,
                        "Acesso negado (Autorização expirada)",
                        f"{nome_autorizado} tentou entrar via facial, mas a validade expirou.",
                        "FACIAL_EXPIRADO",
                        foto_url,
                    )

                    frase_expirada = (
                        f"Acesso negado, {nome_autorizado}. "
                        "O seu período de autorização expirou. Por favor, fale com o responsável da residência."
                    )
                    wav_bytes = sintetizar_wav_memoria(frase_expirada)
                    headers = {
                        "X-Fechadura-Status": "negado",
                        "X-Fechadura-Nome": quote(nome_autorizado),
                    }
                    return Response(content=wav_bytes, status_code=401, media_type="audio/wav", headers=headers)

                # Subcenário 1B: Acesso autorizado
                hora_atual = datetime.now().hour
                hoje = datetime.now().date()

                if 6 <= hora_atual < 12:
                    saudacao_tempo = "Bom dia"
                elif 12 <= hora_atual < 18:
                    saudacao_tempo = "Boa tarde"
                else:
                    saudacao_tempo = "Boa noite"

                tratamento = "guerreiro" if (melhor_match.get("genero") or "M") == "M" else "guerreira"
                saudacao_custom = melhor_match.get("saudacao_customizada")

                if saudacao_custom:
                    frase_final = f"Olá {saudacao_tempo}, {nome_autorizado}! {saudacao_custom}"
                elif melhor_match.get("ultimo_acesso") == hoje:
                    frase_final = (
                        f"Olá {saudacao_tempo}, {nome_autorizado}! que bom ver você novamente por aqui. "
                        f"Pode entrar e fique à vontade, {tratamento}!"
                    )
                else:
                    frase_final = (
                        f"Olá {saudacao_tempo}, {nome_autorizado}! pode entrar. "
                        f"Fique à vontade e tenha um ótimo resto de dia, {tratamento}!"
                    )

                cur.execute("UPDATE usuarios SET ultimo_acesso = %s WHERE id = %s", (hoje, melhor_match["id"]))
                registrar_historico(
                    cur,
                    usuario_id=melhor_match["id"],
                    nome_registrado=nome_autorizado,
                    role_registrada=melhor_match["role"],
                    tipo_evento="FACIAL_OK",
                    autorizado=True,
                    confianca=round(maior_confianca, 4),
                    detalhes=f"Reconhecimento facial aprovado ({maior_confianca * 100:.1f}%).",
                    foto_url=foto_url,
                )
                conn.commit()

                background_tasks.add_task(
                    enviar_notificacao_fcm,
                    "Acesso liberado",
                    f"{nome_autorizado} entrou via reconhecimento facial.",
                    "FACIAL_OK",
                    foto_url,
                )

                wav_bytes = sintetizar_wav_memoria(frase_final)
                headers = {
                    "X-Fechadura-Status": "autorizado",
                    "X-Fechadura-Nome": quote(nome_autorizado),
                }
                return Response(content=wav_bytes, status_code=200, media_type="audio/wav", headers=headers)

            # ------------------------------------------
            # CENÁRIO 2: ROSTO DESCONHECIDO
            # ------------------------------------------
            registrar_historico(
                cur,
                usuario_id=None,
                nome_registrado="Desconhecido",
                role_registrada=None,
                tipo_evento="FACIAL_NEGADO",
                autorizado=False,
                confianca=round(maior_confianca, 4),
                detalhes="Rosto não reconhecido pela IA.",
                foto_url=foto_url,
            )
            conn.commit()

            background_tasks.add_task(
                enviar_notificacao_fcm,
                "Tentativa de acesso negada",
                "Um rosto desconhecido tentou abrir a fechadura.",
                "FACIAL_NEGADO",
                foto_url,
            )

            frase_negada = "Acesso negado. Rosto não reconhecido. Por favor, utilize a sua senha no teclado."
            wav_bytes = sintetizar_wav_memoria(frase_negada)
            headers = {
                "X-Fechadura-Status": "negado",
                "X-Fechadura-Nome": "Desconhecido",
            }
            return Response(content=wav_bytes, status_code=401, media_type="audio/wav", headers=headers)
    finally:
        conn.close()


@app.post("/esp32/validar-pin")
def validar_pin_teclado(body: ValidarPinRequest, background_tasks: BackgroundTasks):
    pin_h = hash_pin(body.pin.strip())
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM usuarios WHERE pin_fechadura_hash = %s", (pin_h,))
            usuario = cur.fetchone()

            if not usuario:
                registrar_historico(
                    cur,
                    usuario_id=None,
                    nome_registrado="Desconhecido",
                    role_registrada=None,
                    tipo_evento="PIN_NEGADO",
                    autorizado=False,
                    detalhes="PIN inválido digitado no teclado 4x4.",
                )
                conn.commit()
                background_tasks.add_task(
                    enviar_notificacao_fcm,
                    "Senha incorreta na porta",
                    "Alguém digitou um PIN inválido no teclado da fechadura.",
                    "PIN_NEGADO",
                )
                return JSONResponse(status_code=401, content={"autorizado": False, "motivo": "PIN incorreto."})

            usuario = dict(usuario)
            valido, motivo_invalidade = usuario_esta_valido_agora(usuario)

            if not valido:
                registrar_historico(
                    cur,
                    usuario_id=usuario["id"],
                    nome_registrado=usuario["nome"],
                    role_registrada=usuario["role"],
                    tipo_evento="PIN_EXPIRADO",
                    autorizado=False,
                    detalhes=motivo_invalidade,
                )
                conn.commit()
                background_tasks.add_task(
                    enviar_notificacao_fcm,
                    "PIN de visitante expirado",
                    f"{usuario['nome']} tentou usar o PIN no teclado, mas a autorização expirou.",
                    "PIN_EXPIRADO",
                )
                return JSONResponse(status_code=401, content={"autorizado": False, "motivo": motivo_invalidade})

            if body.desarmar_alarme and usuario["role"] not in ROLES_DESARME_ALARME:
                registrar_historico(
                    cur,
                    usuario_id=usuario["id"],
                    nome_registrado=usuario["nome"],
                    role_registrada=usuario["role"],
                    tipo_evento="PIN_NEGADO",
                    autorizado=False,
                    detalhes="Visitante tentou desarmar alarme de arrombamento.",
                )
                conn.commit()
                return JSONResponse(
                    status_code=403,
                    content={"autorizado": False, "motivo": "Visitantes não têm permissão para desarmar o alarme."},
                )

            tipo_ev = "ALARME_DESARMADO" if body.desarmar_alarme else "PIN_OK"
            desc = (
                "Alarme de arrombamento silenciado via PIN."
                if body.desarmar_alarme
                else "Acesso liberado via PIN no teclado 4x4."
            )
            cur.execute("UPDATE usuarios SET ultimo_acesso = %s WHERE id = %s", (datetime.now().date(), usuario["id"]))
            registrar_historico(
                cur,
                usuario_id=usuario["id"],
                nome_registrado=usuario["nome"],
                role_registrada=usuario["role"],
                tipo_evento=tipo_ev,
                autorizado=True,
                detalhes=desc,
            )
            conn.commit()
    finally:
        conn.close()

    titulo_push = "Alarme desarmado" if body.desarmar_alarme else "Acesso liberado por senha"
    corpo_push = (
        f"{usuario['nome']} silenciou o alarme na fechadura."
        if body.desarmar_alarme
        else f"{usuario['nome']} abriu a porta usando o teclado."
    )
    background_tasks.add_task(enviar_notificacao_fcm, titulo_push, corpo_push, tipo_ev)

    return {
        "autorizado": True,
        "nome": usuario["nome"],
        "role": usuario["role"],
    }


@app.get("/esp32/comando")
def buscar_comando_esp32():
    """ESP32-S3 consulta a cada ~1,5s para executar abertura remota do aplicativo."""
    limite = datetime.now() - timedelta(seconds=30)
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM comandos_esp32
                WHERE executado = FALSE AND criado_em >= %s
                ORDER BY criado_em ASC
                LIMIT 1
                FOR UPDATE SKIP LOCKED
                """,
                (limite,),
            )
            cmd = cur.fetchone()
            if not cmd:
                return {"tem_comando": False}

            cur.execute(
                "UPDATE comandos_esp32 SET executado = TRUE, executado_em = %s WHERE id = %s",
                (datetime.now(), cmd["id"]),
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "tem_comando": True,
        "comando": cmd["comando"],
        "nome": cmd["nome_usuario"] or "APP",
    }


@app.post("/esp32/evento")
async def registrar_evento_esp32(
    background_tasks: BackgroundTasks,
    tipo_evento: str = Form(..., description="Ex: ALARME_ARROMBAMENTO"),
    detalhes: str = Form("Alerta disparado pelos sensores da fechadura."),
    imagem: Optional[UploadFile] = File(None),
):
    tipo = tipo_evento.strip().upper()
    foto_url = None

    if imagem is not None:
        contents = await imagem.read()
        img_cv2 = decodificar_imagem_com_exif(contents)
        if img_cv2 is not None:
            foto_url = salvar_imagem_midia(img_cv2, "acessos", "alerta")

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            registrar_historico(
                cur,
                usuario_id=None,
                nome_registrado="Sistema de Segurança",
                role_registrada=None,
                tipo_evento=tipo,
                autorizado=False,
                detalhes=detalhes,
                foto_url=foto_url,
            )
        conn.commit()
    finally:
        conn.close()

    if tipo == "ALARME_ARROMBAMENTO":
        background_tasks.add_task(
            enviar_notificacao_fcm,
            "ALERTA DE ARROMBAMENTO!",
            detalhes,
            tipo,
            foto_url,
        )

    return {"status": "sucesso", "foto_url": foto_url}


# ==========================================
# 5. UTILITÁRIO SWAGGER (TESTE DE VOZ KOKORO)
# ==========================================
@app.post("/gerar_audio")
async def gerar_audio(
    texto: str = Form(...),
    nome_voz: str = Form(VOZ_PADRAO, description="Ex: af_sky, af_bella, af_sarah, am_adam, bm_george"),
):
    try:
        wav_bytes = sintetizar_wav_memoria(texto, voz=nome_voz)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        return JSONResponse(status_code=500, content={"erro": "Falha na geração do Kokoro", "detalhes": str(exc)})
