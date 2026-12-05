#include "rt.hpp"

namespace yopennn {
static std::unique_ptr<ymmlib::Caller> theCaller;
ymmlib::Caller &caller() { return *theCaller; }
void setCaller(const ymmlib::Caller &c) { theCaller.reset(new ymmlib::Caller(c)); }
static std::unordered_map<std::string, Class *> &classes() {
	static std::unordered_map<std::string, Class *> c;
	return c;
}
Class &classByName(const std::string &name) { return *classes().at(name); }
void setClass(const std::string &name, Class *c) { classes()[name] = c; }
std::unordered_map<const void *, std::weak_ptr<Obj>> &registry() {
	static std::unordered_map<const void *, std::weak_ptr<Obj>> r;
	return r;
}
ObjP objFrom(const Value &v, const std::string &family, int l, int c) {
	return *static_cast<ObjP *>(classByName(family).handleOf(v, l, c));
}
void checkAlive(const ObjP &o, int l, int c) {
	for (Obj *x = o.get(); x && x->parent; x = x->parent.get())
		if (x->present && !x->present(x->root))
			throw ValueError("OpenNN: this " + x->family + " was replaced or removed by the object it came from; get it again", l, c);
}
ObjP objOf(Args &a) {
	ObjP o = *static_cast<ObjP *>(a.cls->handleOf(a.all[0], a.line, a.col));
	checkAlive(o, a.line, a.col);
	return o;
}
std::vector<ObjP> &pendingTransfers() {
	static std::vector<ObjP> p;
	return p;
}
void adoptTransfers(Args &a) {
	ObjP recv = objOf(a);
	for (auto &o : pendingTransfers()) {
		o->owner = recv->owner; // the receiver deletes it now; the y-- object keeps the receiver alive
		o->parent = recv;
		registry().erase(o->root);
	}
	pendingTransfers().clear();
}
void keep(Args &a, size_t i, const char *name) {
	if (a.cls && a.all.size() > 0 && a.all[0].type == ValueType::INSTANCE)
		a.self()->fields[std::string(" keep ") + name + " " + std::to_string(i)] = a.v(i);
}
size_t given(Args &a) {
	size_t n = a.size();
	while (n > 0 && a.v(n - 1).type == ValueType::NONE)
		n--;
	return n;
}
LangError noMatch(Args &a, const std::string &fn) {
	std::string got;
	for (size_t i = 0; i < given(a); i++)
		got += std::string(i ? ", " : "") + ymmlib::typeOf(a.v(i));
	return TypeError(fn + ": no form of this call takes (" + got + ")", a.line, a.col);
}
LangError failure(Args &a, const std::string &fn, const std::exception &e) {
	std::string msg = fn + ": " + e.what();
	if (dynamic_cast<const std::out_of_range *>(&e))
		return IndexError(msg, a.line, a.col);
	if (dynamic_cast<const std::invalid_argument *>(&e) || dynamic_cast<const std::domain_error *>(&e) || dynamic_cast<const std::length_error *>(&e))
		return ValueError(msg, a.line, a.col);
	return RuntimeError(msg, a.line, a.col);
}
Value wrapObj(const Ctx &cx, const void *root, Class &cls, const char *family) {
	if (!root)
		return Value::None();
	auto it = registry().find(root);
	if (it != registry().end())
		if (ObjP o = it->second.lock())
			return cls.make(new ObjP(o));
	auto o = std::make_shared<Obj>();
	o->root = const_cast<void *>(root);
	o->family = family;
	if (cx.recv) {
		o->owner = cx.recv->owner;
		o->parent = cx.recv;
	}
	o->present = cx.present;
	return cls.make(new ObjP(o));
}
const std::vector<Value> &elementsOf(const Value &v, Args &a) {
	switch (v.type) {
	case ValueType::LIST: return static_cast<ListObject *>(v.ref.get())->elements;
	case ValueType::TUPLE: return static_cast<TupleObject *>(v.ref.get())->elements;
	case ValueType::VECTOR: return static_cast<VectorObject *>(v.ref.get())->elements;
	default: throw TypeError("OpenNN: expected a list, got " + ymmlib::typeOf(v), a.line, a.col);
	}
}
// each check applies only to a value of the kind it checks: another form of the call may take a name instead
void checkIndex(Args &a, size_t i, Index limit, const char *what) {
	if (a.v(i).type != ValueType::INT)
		return;
	Index k = (Index)a.v(i).asInt();
	if (k < 0 || k >= limit)
		throw IndexError(std::string("OpenNN: ") + what + " index " + std::to_string(k) + " is out of range (there are " + std::to_string(limit) + ")", a.line, a.col);
}
void checkIndices(Args &a, size_t i, Index limit, const char *what) {
	if (a.v(i).type != ValueType::LIST)
		return;
	for (const auto &e : elementsOf(a.v(i), a)) {
		if (e.type != ValueType::INT)
			return;
		Index k = (Index)e.asInt();
		if (k < 0 || k >= limit)
			throw IndexError(std::string("OpenNN: ") + what + " index " + std::to_string(k) + " is out of range (there are " + std::to_string(limit) + ")", a.line, a.col);
	}
}
void checkAtLeast(Args &a, size_t i, Index least) {
	if (a.v(i).type == ValueType::INT && (Index)a.v(i).asInt() < least)
		throw ValueError("OpenNN: argument " + std::to_string(i + 1) + " must be at least " + std::to_string(least) + ", got " + std::to_string(a.v(i).asInt()), a.line, a.col);
}
void checkCount(Args &a, size_t i, Index count, const char *what) {
	if (a.v(i).type != ValueType::LIST)
		return;
	Index n = (Index)elementsOf(a.v(i), a).size();
	if (n != count)
		throw ValueError("OpenNN: expected " + std::to_string(count) + " " + what + ", got " + std::to_string(n), a.line, a.col);
}
// the inputs of calculate_outputs: one entry per sample, each of the network's input shape
void checkInputs(Args &a, size_t i, const Shape &input) {
	const auto &samples = elementsOf(a.v(i), a);
	std::function<void(const Value &, size_t)> check = [&](const Value &v, size_t d) {
		if (d == input.rank) {
			if (v.type != ValueType::INT && v.type != ValueType::FLOAT)
				throw TypeError("OpenNN: the inputs nest deeper than the network's input shape", a.line, a.col);
			return;
		}
		const auto &e = elementsOf(v, a);
		if ((Index)e.size() != input[d])
			throw ValueError("OpenNN: wrong input shape", a.line, a.col); // replaced by the message below
		for (const auto &x : e)
			check(x, d + 1);
	};
	for (const auto &s : samples) {
		try {
			check(s, 0);
		} catch (const LangError &) {
			std::string shape;
			for (size_t d = 0; d < input.rank; d++)
				shape += std::string(d ? ", " : "") + std::to_string(input[d]);
			throw ValueError("OpenNN: each input sample must have the network's input shape [" + shape + "]", a.line, a.col);
		}
	}
}
} // namespace yopennn
