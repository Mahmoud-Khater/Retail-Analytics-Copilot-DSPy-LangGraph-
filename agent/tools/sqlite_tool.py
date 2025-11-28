"""SQLite database access and schema introspection."""
import sqlite3
from typing import Dict, List, Any, Optional
from pathlib import Path


class SQLiteTool:
    """Tool for interacting with SQLite database."""
    
    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = db_path
        self._schema_cache = None
    
    def get_schema(self) -> str:
        """Get database schema as a formatted string."""
        if self._schema_cache:
            return self._schema_cache
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get all tables
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name;
        """)
        tables = [row[0] for row in cursor.fetchall()]
        
        schema_parts = []
        for table in tables:
            # Get table info with proper escaping
            # Use double quotes for table names with spaces
            escaped_table = f'"{table}"' if ' ' in table else table
            cursor.execute(f"PRAGMA table_info({escaped_table});")
            columns = cursor.fetchall()
            
            col_defs = []
            for col in columns:
                col_name = col[1]
                col_type = col[2]
                col_defs.append(f"  {col_name} {col_type}")
            
            schema_parts.append(f"{table}(\n" + ",\n".join(col_defs) + "\n)")
        
        conn.close()
        self._schema_cache = "\n\n".join(schema_parts)
        return self._schema_cache
    
    def execute_query(self, sql: str) -> Dict[str, Any]:
        """
        Execute SQL query and return structured result.
        
        Returns:
            Dict with 'columns', 'rows', 'error' keys
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute(sql)
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            
            conn.close()
            
            return {
                "columns": columns,
                "rows": rows,
                "error": None
            }
        except Exception as e:
            return {
                "columns": [],
                "rows": [],
                "error": str(e)
            }
    
    def get_table_names(self) -> List[str]:
        """Get list of all table names."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name;
        """)
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        return tables