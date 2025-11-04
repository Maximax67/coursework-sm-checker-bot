import asyncio
import html
from contextlib import asynccontextmanager
from io import BytesIO
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Dict, List, Tuple

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, Query
from pydantic_settings import BaseSettings
from sqlalchemy import (
    MetaData,
    Table,
    Column,
    Integer,
    String,
    DateTime,
    select,
    update,
    insert,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool
from aiogram import Bot
from aiogram.client.default import DefaultBotProperties


class Settings(BaseSettings):
    DATABASE_URL: str
    TELEGRAM_BOT_TOKEN: str
    TELEGRAM_CHANNEL_ID: str
    SHEET_URL: str

    class Config:
        env_file = ".env"


settings = Settings()  # type: ignore[call-arg]
metadata = MetaData()

sheet_rows = Table(
    "sheet_rows",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("student_name", String, index=True, unique=True),
    Column("data", JSONB),
    Column(
        "last_updated",
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    ),
)

engine = create_async_engine(
    settings.DATABASE_URL, future=True, echo=False, poolclass=NullPool
)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)  # type: ignore[call-overload]


def normalize_value(v: Any, convert_to_bool: bool = False) -> str:
    if isinstance(v, float) and v.is_integer():
        v = str(int(v))
    elif pd.isna(v):
        v = ""

    if isinstance(v, bool) or convert_to_bool:
        v_str = str(v)
        if v_str == "0" or v_str == "Ні":
            return "Ні"

        return "Так" if v else "Ні"

    return str(v).strip()


async def fetch_sheet_bytes(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        r = await client.get(url)
        r.raise_for_status()
        return r.content


async def read_sheet_into_df(sheet_bytes: bytes) -> pd.DataFrame:
    loop = asyncio.get_running_loop()

    def _read() -> pd.DataFrame:
        bio = BytesIO(sheet_bytes)
        return pd.read_excel(bio, header=1, engine="openpyxl")

    df = await loop.run_in_executor(None, _read)

    return df


def extract_rows_from_df(df: pd.DataFrame) -> List[Tuple[str, Dict[str, str]]]:
    rows = []
    headers = list(df.columns)

    for _, r in df.iterrows():
        first6_vals = [normalize_value(r.iloc[i]) for i in range(6)]
        if any(v == "" for v in first6_vals):
            continue

        student_name = normalize_value(r.iloc[3])
        row_dict = {
            str(col): normalize_value(r.get(col), i < 2)
            for i, col in enumerate(headers[7:])
        }
        rows.append((student_name, row_dict))

    return rows


async def ensure_tables() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(metadata.create_all)


async def load_existing_rows_map(conn: AsyncSession) -> Dict[str, Dict[str, str]]:
    q = select(sheet_rows.c.student_name, sheet_rows.c.data)
    res = await conn.execute(q)
    rows = res.fetchall()

    return {r[0]: r[1] for r in rows}


def compare_rows(
    old_data: Dict[str, str],
    new_data: Dict[str, str],
    headers: List[str],
    start_col_idx: int,
) -> List[Tuple[str, str, str]]:
    diffs = []
    for i, col in enumerate(headers[start_col_idx:]):
        col_key = str(col)
        old_v = normalize_value(
            old_data.get(col_key) if isinstance(old_data, dict) else old_data, i < 2
        )
        new_v = normalize_value(
            new_data.get(col_key) if isinstance(new_data, dict) else new_data, i < 2
        )
        if old_v != new_v:
            diffs.append((col_key, old_v, new_v))

    return diffs


def format_diff_message(changes: List[Tuple[str, List[Tuple[str, str, str]]]]) -> str:
    if not changes:
        return ""

    lines = ["<b>Оновлення таблички курсових</b>\n"]
    for student, diffs in changes:
        student_escaped = html.escape(student)
        lines.append(f"<b>{student_escaped}</b>")

        for col, old, new in diffs:
            col_escaped = html.escape(col.replace("\n", " "))
            old_escaped = html.escape(old)
            new_escaped = html.escape(new)

            if old:
                lines.append(
                    f"• {col_escaped}: <b>{old_escaped}</b> → <b>{new_escaped}</b>"
                )
            else:
                lines.append(f"• {col_escaped}: <b>{new_escaped}</b>")

        lines.append("")

    return "\n".join(lines)


async def get_conn() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session


async def startup() -> None:
    await ensure_tables()
    async with AsyncSessionLocal() as conn:
        existing = await load_existing_rows_map(conn)
        if existing:
            return

        try:
            content = await fetch_sheet_bytes(settings.SHEET_URL)
            df = await read_sheet_into_df(content)
            parsed_rows = extract_rows_from_df(df)
        except Exception as e:
            print("Startup: failed to load initial sheet:", e)
            return

        for student_name, row_dict in parsed_rows:
            try:
                await conn.execute(
                    insert(sheet_rows).values(
                        student_name=student_name,
                        data=row_dict,
                        last_updated=datetime.now(timezone.utc),
                    )
                )
            except Exception:
                pass

        await conn.commit()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    await startup()
    yield


app = FastAPI(title="Coursework Checker Bot", lifespan=lifespan)
bot = Bot(
    token=settings.TELEGRAM_BOT_TOKEN, default=DefaultBotProperties(parse_mode="HTML")
)


@app.get("/")
def index() -> Dict[str, bool]:
    return {"ok": True}


@app.get("/refresh")
async def refresh_endpoint(
    conn: AsyncSession = Depends(get_conn),
    silent: bool = Query(False, description="If true, do not send Telegram message"),
) -> Dict[str, Any]:
    try:
        content = await fetch_sheet_bytes(settings.SHEET_URL)
        df = await read_sheet_into_df(content)
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail="Failed to fetch/read sheet")

    headers = list(df.columns)
    parsed_rows = extract_rows_from_df(df)
    start_col_idx = 7

    existing_map = await load_existing_rows_map(conn)
    changes = []

    for student_name, row_dict in parsed_rows:
        old_data = existing_map.get(student_name)
        if old_data is None:
            diffs = []
            for i, col in enumerate(headers[start_col_idx:]):
                colk = str(col)
                new_v = normalize_value(row_dict.get(colk), i < 2)
                if new_v != "":
                    diffs.append((colk, "", new_v))

            if diffs:
                changes.append((student_name, diffs))

            await conn.execute(
                insert(sheet_rows).values(
                    student_name=student_name,
                    data=row_dict,
                    last_updated=datetime.now(timezone.utc),
                )
            )
        else:
            diffs = compare_rows(old_data, row_dict, headers, start_col_idx)
            if diffs:
                changes.append((student_name, diffs))
                await conn.execute(
                    update(sheet_rows)
                    .where(sheet_rows.c.student_name == student_name)
                    .values(data=row_dict, last_updated=datetime.now(timezone.utc))
                )

    await conn.commit()

    if not changes:
        return {"status": "ok", "message": "No changes detected."}

    message = format_diff_message(changes)

    if not silent:
        try:
            await bot.send_message(
                chat_id=settings.TELEGRAM_CHANNEL_ID,
                text=message,
                disable_notification=False,
            )
        except Exception:
            raise HTTPException(status_code=500, detail="Failed to send update message")

    return {
        "status": "ok",
        "sent_to": settings.TELEGRAM_CHANNEL_ID,
        "changes_count": len(changes),
    }
