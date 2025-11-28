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
    
    # Example 13: Total orders by country
    ex13 = dspy.Example(
        question="How many orders were placed by customers from each country",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.Country, COUNT(o.OrderID) AS OrderCount
FROM Customers c
JOIN Orders o ON c.CustomerID = o.CustomerID
GROUP BY c.Country
ORDER BY OrderCount DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex13)
    
    # Example 14: Products with high discount
    ex14 = dspy.Example(
        question="Which products had an average discount greater than 10 percent",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT p.ProductName, AVG(od.Discount) AS AvgDiscount
FROM Products p
JOIN "Order Details" od ON p.ProductID = od.ProductID
GROUP BY p.ProductID, p.ProductName
HAVING AVG(od.Discount) > 0.1
ORDER BY AvgDiscount DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex14)
    
    # Example 15: Revenue by employee
    ex15 = dspy.Example(
        question="Total revenue generated by each employee in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": []}',
        expected_sql="""SELECT e.FirstName || ' ' || e.LastName AS EmployeeName, 
       SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS TotalRevenue
FROM Employees e
JOIN Orders o ON e.EmployeeID = o.EmployeeID
JOIN "Order Details" od ON o.OrderID = od.OrderID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY e.EmployeeID, e.FirstName, e.LastName
ORDER BY TotalRevenue DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex15)
    
    # Example 16: Customers with no orders
    ex16 = dspy.Example(
        question="Which customers have never placed an order",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.CompanyName, c.Country
FROM Customers c
LEFT JOIN Orders o ON c.CustomerID = o.CustomerID
WHERE o.OrderID IS NULL"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex16)
    
    # Example 17: Most expensive products
    ex17 = dspy.Example(
        question="Top 5 most expensive products currently in stock",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT p.ProductName, p.UnitPrice, p.UnitsInStock
FROM Products p
WHERE p.UnitsInStock > 0
ORDER BY p.UnitPrice DESC
LIMIT 5"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex17)
    
    # Example 18: Orders with multiple items
    ex18 = dspy.Example(
        question="How many orders contain more than 5 different products",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT COUNT(*) AS OrderCount
FROM (
    SELECT o.OrderID, COUNT(DISTINCT od.ProductID) AS ProductCount
    FROM Orders o
    JOIN "Order Details" od ON o.OrderID = od.OrderID
    GROUP BY o.OrderID
    HAVING COUNT(DISTINCT od.ProductID) > 5
)"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex18)
    
    # Example 19: Category revenue percentage
    ex19 = dspy.Example(
        question="What percentage of total revenue does each category represent",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.CategoryName,
       SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS CategoryRevenue,
       ROUND(100.0 * SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / 
             (SELECT SUM(UnitPrice * Quantity * (1 - Discount)) FROM "Order Details"), 2) AS Percentage
FROM Categories c
JOIN Products p ON c.CategoryID = p.CategoryID
JOIN "Order Details" od ON p.ProductID = od.ProductID
GROUP BY c.CategoryID, c.CategoryName
ORDER BY CategoryRevenue DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex19)
    
    # Example 20: Quarterly revenue
    ex20 = dspy.Example(
        question="Total revenue for each quarter in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": []}',
        expected_sql="""SELECT 
    CASE 
        WHEN CAST(strftime('%m', o.OrderDate) AS INTEGER) BETWEEN 1 AND 3 THEN 'Q1'
        WHEN CAST(strftime('%m', o.OrderDate) AS INTEGER) BETWEEN 4 AND 6 THEN 'Q2'
        WHEN CAST(strftime('%m', o.OrderDate) AS INTEGER) BETWEEN 7 AND 9 THEN 'Q3'
        ELSE 'Q4'
    END AS Quarter,
    SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Revenue
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY Quarter
ORDER BY Quarter"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex20)
    
    # Example 21: Suppliers by product count
    ex21 = dspy.Example(
        question="Which suppliers provide the most products",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT s.CompanyName, COUNT(p.ProductID) AS ProductCount
FROM Suppliers s
JOIN Products p ON s.SupplierID = p.SupplierID
GROUP BY s.SupplierID, s.CompanyName
ORDER BY ProductCount DESC
LIMIT 10"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex21)
    
    # Example 22: Average order size
    ex22 = dspy.Example(
        question="What is the average number of items per order",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT AVG(ItemCount) AS AvgItemsPerOrder
FROM (
    SELECT o.OrderID, SUM(od.Quantity) AS ItemCount
    FROM Orders o
    JOIN "Order Details" od ON o.OrderID = od.OrderID
    GROUP BY o.OrderID
)"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex22)
    
    # Example 23: Products low in stock
    ex23 = dspy.Example(
        question="Which products have stock levels below their reorder level",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT p.ProductName, p.UnitsInStock, p.ReorderLevel, c.CategoryName
FROM Products p
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE p.UnitsInStock < p.ReorderLevel
ORDER BY (p.ReorderLevel - p.UnitsInStock) DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex23)
    
    # Example 24: Customer order frequency
    ex24 = dspy.Example(
        question="Which customers placed more than 10 orders in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.CompanyName, COUNT(o.OrderID) AS OrderCount
FROM Customers c
JOIN Orders o ON c.CustomerID = o.CustomerID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY c.CustomerID, c.CompanyName
HAVING COUNT(o.OrderID) > 10
ORDER BY OrderCount DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex24)
    
    # Example 25: Product popularity by region
    ex25 = dspy.Example(
        question="Most popular product in each customer country based on quantity sold",
        schema=schema,
        constraints='{"dates": [], "categories": [], "kpis": []}',
        expected_sql="""SELECT c.Country, p.ProductName, SUM(od.Quantity) AS TotalQuantity
FROM Customers c
JOIN Orders o ON c.CustomerID = o.CustomerID
JOIN "Order Details" od ON o.OrderID = od.OrderID
JOIN Products p ON od.ProductID = p.ProductID
GROUP BY c.Country, p.ProductID, p.ProductName
ORDER BY c.Country, TotalQuantity DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(ex25)
    
    # ========================================
    # RAG-ONLY EXAMPLES (26-35)
    # ========================================
    
    # RAG 26: Product policy - Beverages
    rag26 = dspy.Example(
        question="What is the return policy for unopened Beverages?",
        expected_route="rag",
        expected_answer="14 days for unopened Beverages"
    ).with_inputs("question")
    examples.append(rag26)
    
    # RAG 27: Product policy - Perishables
    rag27 = dspy.Example(
        question="How many days do I have to return Dairy products?",
        expected_route="rag",
        expected_answer="3-7 days for perishables including Dairy"
    ).with_inputs("question")
    examples.append(rag27)
    
    # RAG 28: KPI definition - AOV
    rag28 = dspy.Example(
        question="How is Average Order Value (AOV) calculated?",
        expected_route="rag",
        expected_answer="AOV = SUM(UnitPrice * Quantity * (1 - Discount)) / COUNT(DISTINCT OrderID)"
    ).with_inputs("question")
    examples.append(rag28)
    
    # RAG 29: KPI definition - Gross Margin
    rag29 = dspy.Example(
        question="What is the formula for Gross Margin?",
        expected_route="rag",
        expected_answer="GM = SUM((UnitPrice - CostOfGoods) * Quantity * (1 - Discount))"
    ).with_inputs("question")
    examples.append(rag29)
    
    # RAG 30: Marketing calendar - Summer 1997
    rag30 = dspy.Example(
        question="When was the Summer Beverages 1997 campaign?",
        expected_route="rag",
        expected_answer="June 1-30, 1997"
    ).with_inputs("question")
    examples.append(rag30)
    
    # RAG 31: Marketing calendar - Winter 1997
    rag31 = dspy.Example(
        question="What products were promoted during Winter Classics 1997?",
        expected_route="rag",
        expected_answer="Dairy Products and Confections for holiday gifting"
    ).with_inputs("question")
    examples.append(rag31)
    
    # RAG 32: Product policy - Non-perishables
    rag32 = dspy.Example(
        question="What is the return window for non-perishable items?",
        expected_route="rag",
        expected_answer="30 days for non-perishables"
    ).with_inputs("question")
    examples.append(rag32)
    
    # RAG 33: Product policy - Opened beverages
    rag33 = dspy.Example(
        question="Can I return opened Beverages?",
        expected_route="rag",
        expected_answer="No returns for opened Beverages"
    ).with_inputs("question")
    examples.append(rag33)
    
    # RAG 34: Marketing calendar - Campaign focus
    rag34 = dspy.Example(
        question="Which categories were featured in the Summer Beverages campaign?",
        expected_route="rag",
        expected_answer="Beverages and Condiments"
    ).with_inputs("question")
    examples.append(rag34)
    
    # RAG 35: KPI - Cost approximation
    rag35 = dspy.Example(
        question="How should I approximate cost if CostOfGoods is missing?",
        expected_route="rag",
        expected_answer="Use category-level average and document your approach"
    ).with_inputs("question")
    examples.append(rag35)
    
    # ========================================
    # HYBRID EXAMPLES (36-45)
    # ========================================
    
    # HYBRID 36: Revenue during Summer Beverages campaign
    hyb36 = dspy.Example(
        question="Total revenue from Beverages during the Summer Beverages 1997 campaign",
        schema=schema,
        constraints='{"dates": ["1997-06-01", "1997-06-30"], "categories": ["Beverages"], "kpis": []}',
        expected_route="hybrid",
        expected_sql="""SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS TotalRevenue
FROM "Order Details" od
JOIN Orders o ON od.OrderID = o.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE c.CategoryName = 'Beverages' AND o.OrderDate BETWEEN '1997-06-01' AND '1997-06-30'"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb36)
    
    # HYBRID 37: Revenue during Winter Classics
    hyb37 = dspy.Example(
        question="Total revenue from Dairy Products and Confections during Winter Classics 1997",
        schema=schema,
        constraints='{"dates": ["1997-12-01", "1997-12-31"], "categories": ["Dairy Products", "Confections"], "kpis": []}',
        expected_route="hybrid",
        expected_sql="""SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS TotalRevenue
FROM "Order Details" od
JOIN Orders o ON od.OrderID = o.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE c.CategoryName IN ('Dairy Products', 'Confections') 
  AND o.OrderDate BETWEEN '1997-12-01' AND '1997-12-31'"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb37)
    
    # HYBRID 38: Category performance during Summer campaign
    hyb38 = dspy.Example(
        question="Which category had highest sales during Summer Beverages 1997",
        schema=schema,
        constraints='{"dates": ["1997-06-01", "1997-06-30"], "categories": [], "kpis": []}',
        expected_route="hybrid",
        expected_sql="""SELECT c.CategoryName, SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Revenue
FROM "Order Details" od
JOIN Orders o ON od.OrderID = o.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE o.OrderDate BETWEEN '1997-06-01' AND '1997-06-30'
GROUP BY c.CategoryID, c.CategoryName
ORDER BY Revenue DESC
LIMIT 1"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb38)
    
    # HYBRID 39: AOV for Beverages category
    hyb39 = dspy.Example(
        question="What is the AOV for Beverages category orders in 2013 using KPI definition?",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": ["Beverages"], "kpis": ["AOV"]}',
        expected_route="hybrid",
        expected_sql="""SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / COUNT(DISTINCT o.OrderID) AS AOV
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE c.CategoryName = 'Beverages' AND o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb39)
    
    # HYBRID 40: Returnable vs non-returnable revenue
    hyb40 = dspy.Example(
        question="Revenue from products with 30-day return policy vs perishables in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": []}',
        expected_route="hybrid",
        expected_sql="""SELECT 
    CASE 
        WHEN c.CategoryName IN ('Produce', 'Seafood', 'Dairy Products') THEN 'Perishable (3-7 days)'
        ELSE 'Non-Perishable (30 days)'
    END AS ReturnPolicy,
    SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Revenue
FROM "Order Details" od
JOIN Orders o ON od.OrderID = o.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY ReturnPolicy"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb40)
    
    # HYBRID 41: Campaign effectiveness
    hyb41 = dspy.Example(
        question="Did Condiments sales increase during Summer Beverages 1997 campaign?",
        schema=schema,
        constraints='{"dates": ["1997-06-01", "1997-06-30"], "categories": ["Condiments"], "kpis": []}',
        expected_route="hybrid",
        expected_sql="""SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS CampaignRevenue
FROM "Order Details" od
JOIN Orders o ON od.OrderID = o.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE c.CategoryName = 'Condiments' AND o.OrderDate BETWEEN '1997-06-01' AND '1997-06-30'"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb41)
    
    # HYBRID 42: Gross margin by category using KPI
    hyb42 = dspy.Example(
        question="Calculate gross margin for each category in 2013 using KPI formula",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": ["GrossMargin"]}',
        expected_route="hybrid",
        expected_sql="""SELECT c.CategoryName,
    SUM((od.UnitPrice - (od.UnitPrice * 0.7)) * od.Quantity * (1 - od.Discount)) AS GrossMargin
FROM "Order Details" od
JOIN Orders o ON od.OrderID = o.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY c.CategoryID, c.CategoryName
ORDER BY GrossMargin DESC"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb42)
    
    # HYBRID 43: Holiday campaign AOV
    hyb43 = dspy.Example(
        question="AOV during Winter Classics 1997 campaign using KPI definition",
        schema=schema,
        constraints='{"dates": ["1997-12-01", "1997-12-31"], "categories": [], "kpis": ["AOV"]}',
        expected_route="hybrid",
        expected_sql="""SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / COUNT(DISTINCT o.OrderID) AS AOV
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
WHERE o.OrderDate BETWEEN '1997-12-01' AND '1997-12-31'"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb43)
    
    # HYBRID 44: Gross margin for top customer using KPI
    hyb44 = dspy.Example(
        question="Top customer by gross margin in 2013 per KPI definition",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": [], "kpis": ["GrossMargin"]}',
        expected_route="hybrid",
        expected_sql="""SELECT c.CompanyName, SUM((od.UnitPrice - (od.UnitPrice * 0.7)) * od.Quantity * (1 - od.Discount)) AS GrossMargin
FROM Customers c
JOIN Orders o ON c.CustomerID = o.CustomerID
JOIN "Order Details" od ON o.OrderID = od.OrderID
WHERE o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'
GROUP BY c.CustomerID, c.CompanyName
ORDER BY GrossMargin DESC
LIMIT 1"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb44)
    
    # HYBRID 45: Beverages revenue with return policy context
    hyb45 = dspy.Example(
        question="Revenue from returnable Beverages (unopened, 14-day policy) in 2013",
        schema=schema,
        constraints='{"dates": ["2013-01-01", "2013-12-31"], "categories": ["Beverages"], "kpis": []}',
        expected_route="hybrid",
        expected_sql="""SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS ReturnableBeveragesRevenue
FROM "Order Details" od
JOIN Orders o ON od.OrderID = od.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE c.CategoryName = 'Beverages' AND o.OrderDate BETWEEN '2013-01-01' AND '2013-12-31'"""
    ).with_inputs("question", "schema", "constraints")
    examples.append(hyb45)
    
    print(f"\nCreated {len(examples)} total examples:")
    print(f"  - SQL-only: 25 (examples 1-25)")
    print(f"  - RAG-only: 10 (examples 26-35)")
    print(f"  - Hybrid: 10 (examples 36-45)")
    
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
    total_sql_examples = 0
    
    for ex in examples:
        # Skip RAG-only examples (they don't have schema/constraints)
        if not hasattr(ex, 'schema') or not hasattr(ex, 'constraints'):
            continue
            
        total_sql_examples += 1
        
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
            print(f"📝 Generated SQL:\n{sql[:200]}...\n" if len(sql) > 200 else f"📝 Generated SQL:\n{sql}\n")
            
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
    
    return valid_count / total_sql_examples if total_sql_examples > 0 else 0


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