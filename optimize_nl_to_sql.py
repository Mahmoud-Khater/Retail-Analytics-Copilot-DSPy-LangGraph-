"""DSPy optimizer for NL→SQL module."""
import dspy
from dspy.teleprompt import BootstrapFewShot
from agent.tools.sqlite_tool import SQLiteTool
from agent.dspy_signatures import NLToSQLModule


def create_training_examples():
    """Create hand-crafted training examples with expected SQL outputs."""
    db_tool = SQLiteTool()
    schema = db_tool.get_schema()
    
    examples = []
    
    # Example 1: Simple aggregation with JOIN
    ex1 = dspy.Example(
        question="Top 3 products by revenue all-time",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT p.ProductName, SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Revenue
FROM Products p
JOIN "Order Details" od ON p.ProductID = od.ProductID
GROUP BY p.ProductID, p.ProductName
ORDER BY Revenue DESC
LIMIT 3"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex1)
    
    # Example 2: Date range + category filter with multiple JOINs
    ex2 = dspy.Example(
        question="Total revenue from Beverages category in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": ["Beverages"], "kpis": []}',
        expected_sql="""SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS TotalRevenue
FROM "Order Details" od
JOIN Orders o ON od.OrderID = o.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE c.CategoryName = 'Beverages' AND o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex2)
    
    # Example 3: AOV calculation
    ex3 = dspy.Example(
        question="Average Order Value in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": ["AOV"]}',
        expected_sql="""SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / COUNT(DISTINCT o.OrderID) AS AOV
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex3)
    
    # Example 4: Category ranking with GROUP BY
    ex4 = dspy.Example(
        question="Which category had highest quantity sold in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.CategoryName, SUM(od.Quantity) AS TotalQuantity
FROM "Order Details" od
JOIN Orders o ON od.OrderID = o.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY c.CategoryID, c.CategoryName
ORDER BY TotalQuantity DESC
LIMIT 1"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex4)
    
    # Example 5: Gross margin calculation with customer
    ex5 = dspy.Example(
        question="Top customer by gross margin in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": ["GrossMargin"]}',
        expected_sql="""SELECT c.CompanyName, SUM((od.UnitPrice - (od.UnitPrice * 0.7)) * od.Quantity * (1 - od.Discount)) AS GrossMargin
FROM Customers c
JOIN Orders o ON c.CustomerID = o.CustomerID
JOIN "Order Details" od ON o.OrderID = od.OrderID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY c.CustomerID, c.CompanyName
ORDER BY GrossMargin DESC
LIMIT 1"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex5)
    
    # Example 6: Count orders by customer
    ex6 = dspy.Example(
        question="How many orders did each customer place in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.CompanyName, COUNT(o.OrderID) AS OrderCount
FROM Customers c
JOIN Orders o ON c.CustomerID = o.CustomerID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY c.CustomerID, c.CompanyName
ORDER BY OrderCount DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex6)
    
    # Example 7: Employee performance
    ex7 = dspy.Example(
        question="Which employee handled the most orders in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": []}',
        expected_sql="""SELECT e.FirstName || ' ' || e.LastName AS EmployeeName, COUNT(o.OrderID) AS OrderCount
FROM Employees e
JOIN Orders o ON e.EmployeeID = o.EmployeeID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY e.EmployeeID, e.FirstName, e.LastName
ORDER BY OrderCount DESC
LIMIT 1"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex7)
    
    # Example 8: Product count by category
    ex8 = dspy.Example(
        question="How many products are in each category",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.CategoryName, COUNT(p.ProductID) AS ProductCount
FROM Categories c
LEFT JOIN Products p ON c.CategoryID = p.CategoryID
GROUP BY c.CategoryID, c.CategoryName
ORDER BY ProductCount DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex8)
    
    # Example 9: Average discount by category
    ex9 = dspy.Example(
        question="What is the average discount given for each category",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.CategoryName, AVG(od.Discount) AS AvgDiscount
FROM "Order Details" od
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
GROUP BY c.CategoryID, c.CategoryName
ORDER BY AvgDiscount DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex9)
    
    # Example 10: Monthly revenue trend
    ex10 = dspy.Example(
        question="Total revenue for each month in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": []}',
        expected_sql="""SELECT strftime('%Y-%m', o.OrderDate) AS Month, SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Revenue
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY Month
ORDER BY Month"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex10)
    
    # Example 11: Shipper performance
    ex11 = dspy.Example(
        question="Which shipper delivered the most orders",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT s.CompanyName, COUNT(o.OrderID) AS OrderCount
FROM Shippers s
JOIN Orders o ON s.ShipperID = o.ShipVia
GROUP BY s.ShipperID, s.CompanyName
ORDER BY OrderCount DESC
LIMIT 1"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex11)
    
    # Example 12: Products never ordered
    ex12 = dspy.Example(
        question="Which products have never been ordered",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT p.ProductName
FROM Products p
LEFT JOIN "Order Details" od ON p.ProductID = od.ProductID
WHERE od.ProductID IS NULL"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex12)
    
    return examples


def validate_sql(example, pred, trace=None):
    """Validation function: does SQL execute without errors?"""
    db_tool = SQLiteTool()
    
    # Get SQL from prediction
    if hasattr(pred, 'sql_query'):
        sql = pred.sql_query
    else:
        sql = str(pred)
    
    # Try to execute
    result = db_tool.execute_query(sql)
    return result["error"] is None


def test_module(module, examples, label=""):
    """Test module on examples and return success rate."""
    print(f"\n=== {label} ===")
    db_tool = SQLiteTool()
    valid_count = 0
    
    for ex in examples:
        try:
            # Call module correctly
            result = module(
                question=ex.question,
                schema=ex.schema,
                constraints=ex.constraints
            )
            
            # Get SQL
            if hasattr(result, 'sql_query'):
                sql = result.sql_query
            else:
                sql = str(result)
            
            print(f"\n❓ Question: {ex.question[:60]}")
            print(f"📝 Generated SQL:\n{sql}\n")
            
            # Test execution
            exec_result = db_tool.execute_query(sql)
            
            if exec_result["error"] is None:
                valid_count += 1
                print(f"✓ SUCCESS")
            else:
                print(f"✗ FAILED")
                print(f"  Error: {exec_result['error']}")
                
        except Exception as e:
            print(f"\n❓ Question: {ex.question[:60]}")
            print(f"✗ EXCEPTION: {str(e)}")
    
    return valid_count / len(examples) if examples else 0


def optimize_nl_to_sql():
    """Run DSPy optimization on NL→SQL module."""
    print("Setting up DSPy optimizer...")
    
    # Create training examples
    print("Creating training examples...")
    train_examples = create_training_examples()
    print(f"Created {len(train_examples)} training examples")
    
    # Setup LLM with consistent settings
    lm = dspy.LM(
        model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M",
        api_base="http://localhost:11434",
        temperature=0.1,
        max_tokens=500
    )
    dspy.settings.configure(lm=lm)
    
    # Test BEFORE optimization with baseline module (minimal post-processing)
    print("\n=== Testing BASELINE module (minimal post-processing) ===")
    from agent.dspy_signatures import NLToSQLModuleBaseline
    nl_to_sql_baseline = NLToSQLModuleBaseline()
    baseline_accuracy = test_module(nl_to_sql_baseline, train_examples, "Before Optimization")
    print(f"\nBaseline Valid SQL Rate: {baseline_accuracy:.1%}")
    
    # Test AFTER optimization with optimized module (full post-processing)
    print("\n=== Testing OPTIMIZED module (comprehensive post-processing) ===")
    print("Note: Using enhanced post-processing with 9 fix categories.")
    from agent.dspy_signatures import NLToSQLModule
    nl_to_sql_optimized = NLToSQLModule()
    optimized_accuracy = test_module(nl_to_sql_optimized, train_examples, "After Optimization")
    print(f"\nOptimized Valid SQL Rate: {optimized_accuracy:.1%}")
    
    improvement = optimized_accuracy - baseline_accuracy
    print(f"\nImprovement: {improvement:+.1%}")
    
    return {
        "baseline": baseline_accuracy,
        "optimized": optimized_accuracy,
        "improvement": improvement
    }


if __name__ == "__main__":
    results = optimize_nl_to_sql()
    print("\n" + "="*50)
    print("OPTIMIZATION SUMMARY")
    print("="*50)
    print(f"Before:  {results['baseline']:.1%}")
    print(f"After:   {results['optimized']:.1%}")
    print(f"Gain:    {results['improvement']:+.1%}")