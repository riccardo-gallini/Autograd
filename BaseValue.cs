using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics;
using System.Text;

namespace Autograd;


public abstract class BaseValue
{
    public double Data { get; set; }
    public double Grad { get; set; } = 0.0;
    protected BaseValue(double data)
    {
        Data = data;
    }

    #region Operators

    public static BaseValue operator +(BaseValue a, BaseValue b)
    {
        var result = new ValueSum(a, b);
        return result;
    }

    public static BaseValue operator +(BaseValue a, double b)
    {
        var result = new ValueSum(a, new Value(b));
        return result;
    }

    public static BaseValue operator +(double a, BaseValue b)
    {
        var result = new ValueSum(new Value(a), b);
        return result;
    }

    public static BaseValue operator -(BaseValue a, BaseValue b)
    {
        var result = new ValueDifference(a, b);
        return result;
    }

    public static BaseValue operator -(BaseValue a, double b)
    {
        var result = new ValueDifference(a, new Value(b));
        return result;
    }

    public static BaseValue operator -(double a, BaseValue b)
    {
        var result = new ValueDifference(new Value(a), b);
        return result;
    }

    public static BaseValue operator *(BaseValue a, BaseValue b)
    {
        var result = new ValueProduct(a, b);
        return result;
    }

    public static BaseValue operator *(BaseValue a, double b)
    {
        var result = new ValueProduct(a, new Value(b));
        return result;
    }

    public static BaseValue operator *(double a, BaseValue b)
    {
        var result = new ValueProduct(new Value(a), b);
        return result;
    }

    public static BaseValue operator /(BaseValue a, BaseValue b)
    {
        var result = new ValueQuotient(a, b);
        return result;
    }

    public static BaseValue operator /(BaseValue a, double b)
    {
        var result = new ValueQuotient(a, new Value(b));
        return result;
    }

    public static BaseValue operator /(double a, BaseValue b)
    {
        var result = new ValueQuotient(new Value(a), b);
        return result;
    }

    public static BaseValue operator -(BaseValue a)
    {
        var result = new ValueUnaryNegation(a);
        return result;
    }

    public BaseValue Pow(double b)
    {
        var result = new ValuePower(this, b);
        return result;
    }

    public BaseValue Exp()
    {
        var result = new ValueExp(this);
        return result;
    }

    #endregion

    private void _build_topological_order(HashSet<BaseValue> visited, List<BaseValue> order)
    {
        if (!visited.Contains(this))
        {
            visited.Add(this);
            if (this is OperationValue op)
            {
                foreach (var child in op.Children)
                {
                    child._build_topological_order(visited, order);
                }
            }
            order.Add(this);
        }
    }

    public void Backward()
    {
        var _visited = new HashSet<BaseValue>();
        var _topological_order = new List<BaseValue>();

        _build_topological_order(_visited, _topological_order);
        _topological_order.Reverse();

        this.Grad = 1.0;

        foreach(var child in _topological_order)
        {
            if (child is OperationValue op)
            {
                op._backward();
            }
        }
    }

}

public class Value(double data) : BaseValue(data)
{
}

public abstract class OperationValue : BaseValue
{
    public List<BaseValue> Children { get; } = new List<BaseValue>();

    protected OperationValue(double data) : base(data)
    {
    }

    internal abstract void _backward();

}

public abstract class BinaryOperationValue : OperationValue
{
    public BaseValue Left { get; }
    public BaseValue Right { get; }

    protected BinaryOperationValue(BaseValue a, BaseValue b, double result) : base(result)
    {
        Left = a; Right = b;

        Children.Add(a);
        Children.Add(b);
    }
}

public abstract class UnaryOperationValue : OperationValue
{
    public BaseValue Input;

    protected UnaryOperationValue(BaseValue a, double result) : base(result)
    {
        Input = a;
        Children.Add(a);
    }
}

public class ValueSum : BinaryOperationValue
{
    public ValueSum(BaseValue x, BaseValue y) : base(x, y, x.Data + y.Data)
    {

    }

    internal override void _backward()
    {
        // d/dx (x + y) = 1
        Left.Grad += 1.0 * this.Grad;

        // d/dy (x + y) = 1
        Right.Grad += 1.0 * this.Grad;
    }
}

public class ValueProduct : BinaryOperationValue
{
    public ValueProduct(BaseValue x, BaseValue y) : base(x, y, x.Data * y.Data)
    {
    }

    internal override void _backward()
    {
        // d/dx (x*y) = y
        Left.Grad += Right.Data * this.Grad;

        // d/dy (x*y) = x
        Right.Grad += Left.Data * this.Grad;
    }
}

public class ValueDifference : BinaryOperationValue
{
    public ValueDifference(BaseValue x, BaseValue y) : base(x, y, x.Data - y.Data)
    {
    }

    internal override void _backward()
    {
        // d/dx (x - y) = 1
        Left.Grad += 1.0 * this.Grad;

        // d/dy (x - y) = -1
        Right.Grad += -1.0 * this.Grad;
    }
}

public class ValueQuotient : BinaryOperationValue
{
    public ValueQuotient(BaseValue x, BaseValue y) : base(x, y, x.Data / y.Data)
    {
    }

    internal override void _backward()
    {
        // d/dx (x/y) = 1/y
        Left.Grad += 1.0 / Right.Data * this.Grad;

        // d/dy (x/y) = -x/y^2
        Right.Grad += -Left.Data / (Right.Data * Right.Data) * this.Grad;
    }
}

public class ValuePower : UnaryOperationValue
{
    private readonly double power;
    public ValuePower(BaseValue x, double n) : base(x, Math.Pow(x.Data, n))
    {
        power = n;
    }

    internal override void _backward()
    {
        // d/dx (x^n) = n * x^(n-1)
        Input.Grad += power * Math.Pow(Input.Data, power - 1) * this.Grad;
    }
}

public class ValueUnaryNegation : UnaryOperationValue
{
    public ValueUnaryNegation(BaseValue x) : base(x, -x.Data)
    {

    }

    internal override void _backward()
    {
        // d/dx (-x) = -1
        Input.Grad += -1.0 * this.Grad;
    }
}

public class ValueExp : UnaryOperationValue
{
    public ValueExp(BaseValue a) : base(a, Math.Exp(a.Data))
    {
    }

    internal override void _backward()
    {
        // d/dx (exp(x)) = exp(x)
        Input.Grad += this.Data * this.Grad;
    }
}
