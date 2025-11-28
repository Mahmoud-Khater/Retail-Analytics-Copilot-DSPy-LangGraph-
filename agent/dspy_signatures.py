"""DSPy signatures and modules for the agent."""
import dspy
from typing import Literal
import re

class RouterSignature(dspy.Signature):
    """Route question to appropriate handler."""
    question = dspy.InputField(desc="User question about retail analytics")
    context = dspy.InputField(desc="Available data sources: docs, database")
    route = dspy.OutputField(desc="Route: 'rag' for policy/definitions, 'sql' for numbers/data, 'hybrid' for both")


class NLToSQLSignature(dspy.Signature):
    """Convert natural language to SQL query."""
    question = dspy.InputField(desc="User question requiring database query")
    db_schema = dspy.InputField(desc="Database schema with table and column definitions")
    constraints = dspy.InputField(desc="Extracted constraints: dates, categories, filters")
    sql_query = dspy.OutputField(desc="Valid SQLite SELECT query. Use double quotes for table names with spaces like \"Order Details\". Return ONLY the SQL query, no explanations.")


class SynthesizerSignature(dspy.Signature):
    """Synthesize final answer from retrieved data."""
    question = dspy.InputField(desc="Original user question")
    format_hint = dspy.InputField(desc="Required output format: int, float, dict, or list")
    rag_results = dspy.InputField(desc="Retrieved document chunks with IDs")
    sql_results = dspy.InputField(desc="SQL query results: columns and rows")
    answer = dspy.OutputField(desc="Formatted answer matching format_hint exactly")
    explanation = dspy.OutputField(desc="Brief 1-2 sentence explanation")
    citations = dspy.OutputField(desc="Comma-separated list of table names and doc chunk IDs used")


class RouterModule(dspy.Module):
    """DSPy module for routing questions."""
    
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(RouterSignature)
    
    def forward(self, question: str) -> str:
        context = """Available data sources:
        - Documents: product_policy.md (return policies), kpi_definitions.md (AOV, Gross Margin formulas), 
          marketing_calendar.md (campaign dates), catalog.md (category listings)
        - Database tables: Orders, Order Details, Products, Categories, Customers, Employees, Shippers, Suppliers"""
        result = self.predictor(question=question, context=context)
        
        # Extract route from response
        route_text = result.route.lower()
        if 'hybrid' in route_text:
            return 'hybrid'
        elif 'sql' in route_text:
            return 'sql'
        elif 'rag' in route_text:
            return 'rag'
        else:
            # Default to hybrid if unclear
            return 'hybrid'


class NLToSQLModuleBaseline(dspy.Module):
    """Baseline NL→SQL module with minimal post-processing."""
    
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(NLToSQLSignature)
    
    def forward(self, question: str, schema: str, constraints: str) -> str:
        enhanced_prompt = f"""
{question}

CRITICAL SQL RULES (must follow exactly):
1. Table names with spaces MUST be wrapped in double quotes (e.g., "Order Details")
2. Table names without spaces need no quotes (e.g., Orders, Products, Categories)
3. Use proper date filtering: WHERE DateColumn BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'
4. Revenue calculation: SUM(UnitPrice * Quantity * (1 - Discount))
5. Always use proper JOINs with ON conditions
6. Column names are case-sensitive in SQLite

Constraints to apply: {constraints}

Return ONLY the SQL query, nothing else.
"""
        
        result = self.predictor(
            question=enhanced_prompt,
            db_schema=schema[:],
            constraints=constraints
        )
        
        # MINIMAL post-processing for baseline
        sql = result.sql_query.strip()
        
        # Only basic markdown removal
        if '```' in sql:
            lines = sql.split('\n')
            sql_lines = []
            in_code_block = False
            for line in lines:
                if line.strip().startswith('```'):
                    in_code_block = not in_code_block
                    continue
                if in_code_block or not line.strip().startswith('```'):
                    sql_lines.append(line)
            sql = '\n'.join(sql_lines).strip()
        
        return sql


class NLToSQLModule(dspy.Module):
    """Optimized NL→SQL module with comprehensive post-processing."""
    
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(NLToSQLSignature)
    
    def forward(self, question: str, schema: str, constraints: str) -> str:
        enhanced_prompt = f"""
{question}

CRITICAL SQL RULES (must follow exactly):
1. Table names with spaces MUST be wrapped in double quotes (e.g., "Order Details")
2. Table names without spaces need no quotes (e.g., Orders, Products, Categories)
3. Use proper date filtering: WHERE DateColumn BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'
4. Revenue calculation: SUM(UnitPrice * Quantity * (1 - Discount))
5. Always use proper JOINs with ON conditions
6. Column names are case-sensitive in SQLite

Constraints to apply: {constraints}

Return ONLY the SQL query, nothing else.
"""
        
        result = self.predictor(
            question=enhanced_prompt,
            db_schema=schema[:],  # Limit schema to avoid overwhelming the model
            constraints=constraints
        )
        
        # Extract and clean SQL
        sql = result.sql_query.strip()
        
        # Fix common errors generated by LLMs
        
        # 1. Fix escaped double quotes: ""Order Details"" → "Order Details"
        # Apply multiple times to catch nested escaping
        for _ in range(3):
            sql = re.sub(r'""([^"]+)""', r'"\1"', sql)
        
        # 1b. Fix AS "Order Details" pattern (appears in some queries)
        sql = re.sub(r'AS\s+""([^"]+)""', r'AS \1', sql, flags=re.IGNORECASE)
        
        # 2. Fix unquoted "Order Details" in JOIN/FROM clauses
        # Pattern: JOIN Order Details → JOIN "Order Details"
        sql = re.sub(r'\b(JOIN|FROM)\s+Order\s+Details\b', r'\1 "Order Details"', sql, flags=re.IGNORECASE)
        
        # 3. Fix Order_Details (underscore) variant
        sql = sql.replace('Order_Details', '"Order Details"')
        
        # 4. Fix table names with spaces that might be missing quotes
        sql = sql.replace('OrderDetails', '"Order Details"')
        if 'Order Details' in sql and '"Order Details"' not in sql:
            sql = sql.replace('Order Details', '"Order Details"')
        
        # 5. Fix common BETWEEN typos
        sql = sql.replace('BETWEWEN', 'BETWEEN')
        sql = sql.replace('BETWEDIR', 'BETWEEN')
        sql = sql.replace('BETWEN', 'BETWEEN')
        
        # 6. Fix COUNT(*) syntax errors
        sql = re.sub(r'COUNT\([a-zA-Z_]+\.\*\)', r'COUNT(*)', sql)
        
        # 7. Fix common column name errors
        sql = sql.replace('o.Date', 'o.OrderDate')
        sql = sql.replace('DateColumn', 'OrderDate')
        # Fix Date in strftime calls - match Date after comma before closing paren
        sql = re.sub(r',\s*Date\s*\)', r', o.OrderDate)', sql)
        
        # 8. Fix ambiguous column names in GROUP BY
        sql = re.sub(r'GROUP BY\s+EmployeeID\b', 'GROUP BY e.EmployeeID', sql, flags=re.IGNORECASE)
        sql = re.sub(r'GROUP BY\s+CustomerID\b', 'GROUP BY Customers.CustomerID', sql, flags=re.IGNORECASE)
        
        # 9. Fix single quotes around table names (should not have quotes)
        sql = sql.replace("'Categories'", "Categories")
        sql = sql.replace("'Products'", "Products")
        sql = sql.replace("'Orders'", "Orders")
        sql = sql.replace("'Customers'", "Customers")
        sql = sql.replace('"Customers"', "Customers")
        sql = sql.replace('"Products"', "Products")
        
        # Remove markdown code blocks
        if '```' in sql:
            lines = sql.split('\n')
            sql_lines = []
            in_code_block = False
            for line in lines:
                if line.strip().startswith('```'):
                    in_code_block = not in_code_block
                    continue
                if in_code_block or not line.strip().startswith('```'):
                    sql_lines.append(line)
            sql = '\n'.join(sql_lines).strip()
        
        return sql


class SynthesizerModule(dspy.Module):
    """DSPy module for synthesizing final answers."""
    
    def __init__(self):
        super().__init__()
        self.predictor = dspy.Predict(SynthesizerSignature)
    
    def forward(self, question: str, format_hint: str, rag_results: str, sql_results: str):
        result = self.predictor(
            question=question,
            format_hint=format_hint,
            rag_results=rag_results,
            sql_results=sql_results
        )
        
        return {
            'answer': result.answer,
            'explanation': result.explanation,
            'citations': result.citations
        }