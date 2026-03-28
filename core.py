import re
import sqlite3
from datetime import datetime

# Настройки базы данных
DB_NAME = "trading_journal.db"

def init_db():
    """Создает таблицу, если она еще не существует"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            side TEXT,
            entry_price REAL,
            exit_price REAL,
            units INTEGER,
            pnl REAL,
            strategy_tag TEXT,
            commission REAL DEFAULT 0.0,
            open_time DATETIME DEFAULT CURRENT_TIMESTAMP,
            close_time DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def parse_trade_string(text, strategy="#Default"):
    """
    Разбирает строку: 
    'Close short position for symbol FX:EURUSD at price 1.15843 for 72000 units. Position AVG Price was 1.160800'
    """
    try:
        # Ищем ключевые данные через Regular Expressions
        symbol = re.search(r'symbol ([\w:]+)', text).group(1)
        side = "SHORT" if "short" in text.lower() else "LONG"
        exit_price = float(re.search(r'at price ([\d.]+)', text).group(1))
        units = int(re.search(r'for (\d+) units', text).group(1))
        entry_price = float(re.search(r'Price was ([\d.]+)', text).group(1))
        
        # Расчет PnL (профита)
        if side == "SHORT":
            pnl = (entry_price - exit_price) * units
        else:
            pnl = (exit_price - entry_price) * units
            
        return {
            "symbol": symbol,
            "side": side,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "units": units,
            "pnl": pnl,
            "strategy": strategy
        }
    except Exception as e:
        print(f"Ошибка парсинга: {e}")
        return None

def save_trade(data):
    """Сохраняет данные в SQLite"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO trades (symbol, side, entry_price, exit_price, units, pnl, strategy_tag)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (data['symbol'], data['side'], data['entry_price'], 
          data['exit_price'], data['units'], data['pnl'], data['strategy']))
    conn.commit()
    conn.close()
    print(f"✅ Сделка по {data['symbol']} сохранена! PnL: {data['pnl']:.2f}")

# --- ТЕСТОВЫЙ ЗАПУСК ---
if __name__ == "__main__":
    init_db()
    raw_input = "Close short position for symbol FX:EURUSD at price 1.15843 for 72000 units. Position AVG Price was 1.160800"
    trade_data = parse_trade_string(raw_input, strategy="#TrendFollow")
    
    if trade_data:
        save_trade(trade_data)