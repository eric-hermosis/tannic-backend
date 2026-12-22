#ifndef TANNIC_CPU_TEMPLATES_F_HPP
#define TANNIC_CPU_TEMPLATES_F_HPP
#include <cmath> 

class Neg {
public:
    template<typename T>
    auto operator()(T x) const noexcept {
        return -x;
    }
};

class Add {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x + y;
    }
};
 
class Sub {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x - y;
    }
};
 
class Mul {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x * y;
    }
};

class Div {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x / y;
    }
};
 
class Pow {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return std::pow(x, y);
    }
}; 

class Log { 
public:
    template<typename T>
    auto operator()(T x) const noexcept {
        return std::log(x);
    }
};

class Exp { 
public:
    template<typename T>
    auto operator()(T x) const noexcept {
        return std::exp(x);
    }
};

class Sqrt { 
public:
    template<typename T>
    auto operator()(T x) const noexcept {
        return std::sqrt(x);
    }
};

class Abs {
public:
    template<class T>
    auto operator()(T x) const noexcept {
        return std::abs(x);
    }
};

class Sin {
public:
    template<class T>
    auto operator()(T x) const noexcept {
        return std::sin(x);
    }
};

class Cos {
public:
    template<class T>
    auto operator()(T x) const noexcept {
        return std::cos(x);
    }
};

class Tan {
public:
    template<class T>
    auto operator()(T x) const noexcept {
        return std::tan(x);
    }
};

class Sinh {
public:
    template<class T>
    auto operator()(T x) const noexcept {
        return std::sinh(x);
    }
};

class Cosh {
public:
    template<class T>
    auto operator()(T x) const noexcept {
        return std::cosh(x);
    }
};

class Tanh {
public:
    template<class T>
    auto operator()(T x) const noexcept {
        return std::tanh(x);
    }
}; 

class EQ {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x == y;
    }
};

class NE {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x != y;
    }
};

class GT {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x > y;
    }
};

class GE {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x >= y;
    }
};

class LT {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x < y;
    }
};

class LE {
public:
    template<class T, class U>
    auto operator()(T x, U y) const noexcept {
        return x <= y;
    }
};

#endif