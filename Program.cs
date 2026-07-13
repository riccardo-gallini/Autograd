using Autograd;

var A = new Value(5.0);
var B = new Value(2.0);


var x = new Value(9.0);


var Y = A * x.Pow(2) + B;

Y.Backward();


var pippo = 1;







