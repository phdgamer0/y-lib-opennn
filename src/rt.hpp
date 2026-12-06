// Runtime of the OpenNN binding: value conversions both ways, and the lifetime of OpenNN objects held by y--.
// The generated files (src_gen/) call only what is declared here and in gen.hpp.
#pragma once
#include <opennn/opennn.h>
#include "ymmlib.hpp"
#include <memory>
#include <optional>

namespace yopennn {
using namespace opennn;
using ymmlib::Args;
using ymmlib::Class;

// ------------------------------------------------------------------------------------------- enums
// A y-- enum member is its number in a vocabulary: the words OpenNN knows ("Input", "Target", ...) in a fixed order.
struct Vocab {
	const char *name;
	std::vector<const char *> words;
};
inline long long vocabIndex(const Value &v, Args &a, const Vocab &vo) {
	if (v.type != ValueType::INT || v.asInt() < 0 || v.asInt() >= (long long)vo.words.size())
		throw ValueError(std::string("OpenNN: expected a member of ") + vo.name, a.line, a.col);
	return v.asInt();
}
inline std::string vocabWord(const Value &v, Args &a, const Vocab &vo) { return vo.words[(size_t)vocabIndex(v, a, vo)]; }
inline std::string vocabArg(Args &a, size_t i, const Vocab &vo) { return vocabWord(a.v(i), a, vo); }
inline std::vector<std::string> vocabListArg(Args &a, size_t i, const Vocab &vo) {
	std::vector<std::string> out;
	if (a.v(i).type != ValueType::LIST)
		throw TypeError(std::string("OpenNN: expected a list of ") + vo.name, a.line, a.col);
	for (const auto &e : static_cast<ListObject *>(a.v(i).ref.get())->elements)
		out.push_back(vocabWord(e, a, vo));
	return out;
}
// a word OpenNN returned -> its member (-1 for a word that is not in the vocabulary)
inline Value vocabValue(const Vocab &vo, const std::string &w) {
	for (size_t i = 0; i < vo.words.size(); i++)
		if (w == vo.words[i])
			return Value::Int((long long)i);
	return Value::Int(-1);
}
inline Value vocabValues(const Vocab &vo, const std::vector<std::string> &ws) {
	std::vector<Value> out;
	for (const auto &w : ws)
		out.push_back(vocabValue(vo, w));
	return Value::List(out);
}

// ------------------------------------------------------------------------------------------- objects
// Every OpenNN object seen by y-- is an Obj. `owner` keeps the C++ object alive: the object itself when y-- made it,
// or the object it was taken from (a layer of a network, the loss of a training strategy). `root` is the object as a
// pointer to the root class of its family (Layer*, Loss*, ...). A borrowed object can check that its parent still
// holds it (`present`), so a replaced optimizer reports an error instead of touching freed memory.
struct Obj {
	std::shared_ptr<void> owner;
	void *root = nullptr;
	std::shared_ptr<Obj> parent;
	std::function<bool(const void *)> present;
	std::shared_ptr<bool> given; // made by y--: true once ownership went to another object (add_layer)
	std::string family;
};
using ObjP = std::shared_ptr<Obj>;

Class &classByName(const std::string &name);
void setClass(const std::string &name, Class *c);
std::unordered_map<const void *, std::weak_ptr<Obj>> &registry();

ObjP objFrom(const Value &v, const std::string &family, int l, int c);
void checkAlive(const ObjP &o, int l, int c);
ObjP objOf(Args &a);

template <class T, class Root> T *castTo(const ObjP &o, int l, int c) {
	Root *r = static_cast<Root *>(o->root);
	T *t;
	if constexpr (std::is_same<T, Root>::value)
		t = r;
	else
		t = dynamic_cast<T *>(r);
	if (!t)
		throw TypeError("OpenNN: this object is not of the kind the call needs", l, c);
	return t;
}
template <class T, class Root> T *selfPtr(Args &a, const ObjP &o) { return castTo<T, Root>(o, a.line, a.col); }
// an object argument; nullable: None gives nullptr
template <class T, class Root> T *objArg(Args &a, size_t i, bool nullable, const char *family) {
	if (!a.has(i)) {
		if (nullable)
			return nullptr;
		throw TypeError("OpenNN: argument " + std::to_string(i + 1) + " must not be None", a.line, a.col);
	}
	ObjP o = objFrom(a.v(i), family, a.line, a.col);
	checkAlive(o, a.line, a.col);
	return castTo<T, Root>(o, a.line, a.col);
}
// an object passed where OpenNN takes ownership (unique_ptr): it then belongs to the receiver
std::vector<ObjP> &pendingTransfers();
template <class Root> std::unique_ptr<Root> transfer(Args &a, size_t i, const char *family) {
	ObjP o = objFrom(a.v(i), family, a.line, a.col);
	if (!o->given || *o->given || o->parent)
		throw ValueError("OpenNN: this object already belongs to another one; make a new one", a.line, a.col);
	*o->given = true;
	pendingTransfers().push_back(o);
	return std::unique_ptr<Root>(static_cast<Root *>(o->root));
}
void adoptTransfers(Args &a);
// the receiver keeps an object argument alive (OpenNN stores the raw pointer)
void keep(Args &a, size_t i, const char *name);
// a new object made by y--
template <class T, class Root> void *own(T *p, const char *family) {
	auto o = std::make_shared<Obj>();
	o->given = std::make_shared<bool>(false);
	std::shared_ptr<bool> given = o->given;
	o->owner = std::shared_ptr<void>(static_cast<void *>(p), [given](void *q) {
		if (!*given)
			delete static_cast<T *>(q);
	});
	o->root = static_cast<Root *>(p);
	o->family = family;
	registry()[o->root] = o;
	return new ObjP(o);
}
inline void releaseObj(void *p) { delete static_cast<ObjP *>(p); }

// ------------------------------------------------------------------------------------------- results
struct Ctx {
	Args &a;
	ObjP recv;                                // the object the call was made on (for a borrowed result)
	std::function<bool(const void *)> present; // for a result object: is it still held by recv?
};
size_t given(Args &a); // number of arguments up to the last one that is not None
LangError noMatch(Args &a, const std::string &fn);
// an exception thrown by OpenNN -> a y-- error (invalid_argument and out_of_range are ValueError / IndexError)
LangError failure(Args &a, const std::string &fn, const std::exception &e);
// a result object: the y-- object of an OpenNN pointer
Value wrapObj(const Ctx &cx, const void *root, Class &cls, const char *family);

template <class T> struct is_vector : std::false_type {};
template <class T, class A> struct is_vector<std::vector<T, A>> : std::true_type {};

inline Value toV(const Ctx &, bool v) { return Value::Bool(v); }
template <class T, typename std::enable_if<std::is_integral<T>::value && !std::is_same<T, bool>::value && !std::is_same<T, char>::value, int>::type = 0>
Value toV(const Ctx &, T v) { return Value::Int((long long)v); }
template <class T, typename std::enable_if<std::is_floating_point<T>::value, int>::type = 0>
Value toV(const Ctx &, T v) { return Value::Float((double)v); }
inline Value toV(const Ctx &, const std::string &v) { return Value::String(v); }
inline Value toV(const Ctx &, const char *v) { return Value::String(v ? v : ""); }
inline Value toV(const Ctx &, std::string_view v) { return Value::String(std::string(v)); }
inline Value toV(const Ctx &, const std::filesystem::path &v) { return Value::String(v.string()); }
inline Value toV(const Ctx &, const Shape &s) {
	std::vector<Value> out;
	for (size_t i = 0; i < s.rank; i++)
		out.push_back(Value::Int(s[i]));
	return Value::List(out);
}
template <class T> Value toV(const Ctx &cx, const std::unique_ptr<T> &p) { return toV(cx, p.get()); }
template <class T> Value toV(const Ctx &cx, const std::vector<T> &v);
template <class A, class B> Value toV(const Ctx &cx, const std::pair<A, B> &p);
template <class T, size_t N> Value toV(const Ctx &cx, const std::array<T, N> &v);
template <class T> Value toV(const Ctx &cx, const std::optional<T> &v);
template <class V> Value toV(const Ctx &cx, const std::map<std::string, V> &m);
template <class V> Value toV(const Ctx &cx, const std::unordered_map<std::string, V> &m);
template <class S, int R, int C, int O, int MR, int MC> Value toV(const Ctx &cx, const Eigen::Matrix<S, R, C, O, MR, MC> &m);
template <class S, int N, int O, class I> Value toV(const Ctx &cx, const Eigen::Tensor<S, N, O, I> &t);
template <class T> struct From;
template <class T> T fromV(const Value &v, Args &a);
}
#include "gen_decl.hpp" // enums, dict structs and object pointers of OpenNN (generated declarations)
namespace yopennn {
template <class T> Value toV(const Ctx &cx, const std::vector<T> &v) {
	std::vector<Value> out;
	out.reserve(v.size());
	for (const auto &e : v)
		out.push_back(toV(cx, e));
	return Value::List(out);
}
inline Value toV(const Ctx &, const std::vector<bool> &v) {
	std::vector<Value> out;
	for (bool e : v)
		out.push_back(Value::Bool(e));
	return Value::List(out);
}
template <class A, class B> Value toV(const Ctx &cx, const std::pair<A, B> &p) { return Value::List({toV(cx, p.first), toV(cx, p.second)}); }
template <class T, size_t N> Value toV(const Ctx &cx, const std::array<T, N> &v) {
	std::vector<Value> out;
	for (const auto &e : v)
		out.push_back(toV(cx, e));
	return Value::List(out);
}
template <class T> Value toV(const Ctx &cx, const std::optional<T> &v) { return v ? toV(cx, *v) : Value::None(); }
template <class V> Value toV(const Ctx &cx, const std::map<std::string, V> &m) {
	std::unordered_map<Value, Value, ValueHash, ValueEqual> out;
	for (const auto &kv : m)
		out[Value::String(kv.first)] = toV(cx, kv.second);
	return Value::Dict(out);
}
template <class V> Value toV(const Ctx &cx, const std::unordered_map<std::string, V> &m) {
	std::unordered_map<Value, Value, ValueHash, ValueEqual> out;
	for (const auto &kv : m)
		out[Value::String(kv.first)] = toV(cx, kv.second);
	return Value::Dict(out);
}
template <class S, int R, int C, int O, int MR, int MC> Value toV(const Ctx &cx, const Eigen::Matrix<S, R, C, O, MR, MC> &m) {
	std::vector<Value> rows;
	if (C == 1 || R == 1) { // a vector
		for (Eigen::Index i = 0; i < m.size(); i++)
			rows.push_back(toV(cx, (S)m(i)));
		return Value::List(rows);
	}
	for (Eigen::Index i = 0; i < m.rows(); i++) {
		std::vector<Value> row;
		for (Eigen::Index j = 0; j < m.cols(); j++)
			row.push_back(toV(cx, (S)m(i, j)));
		rows.push_back(Value::List(row));
	}
	return Value::List(rows);
}
// nested lists, first index outermost, whatever the storage order
template <class S, int N, int O, class I> Value toV(const Ctx &cx, const Eigen::Tensor<S, N, O, I> &t) {
	if constexpr (N == 0)
		return toV(cx, t());
	else {
		std::array<I, N> idx{};
		std::function<Value(int)> level = [&](int d) -> Value {
			std::vector<Value> out;
			for (I i = 0; i < t.dimension(d); i++) {
				idx[d] = i;
				out.push_back(d == N - 1 ? toV(cx, t(idx)) : level(d + 1));
			}
			return Value::List(out);
		};
		return level(0);
	}
}

// ------------------------------------------------------------------------------------------- arguments
template <class T> struct From {
	static T get(const Value &v, Args &a) {
		if constexpr (std::is_same<T, bool>::value)
			return v.asBool();
		else if constexpr (std::is_integral<T>::value)
			return (T)v.asInt();
		else if constexpr (std::is_floating_point<T>::value)
			return v.type == ValueType::INT ? (T)v.asInt() : (T)v.asFloat();
		else
			static_assert(sizeof(T) == 0, "no conversion from a y-- value to this C++ type");
		(void)a;
	}
};
template <class T> T fromV(const Value &v, Args &a) { return From<T>::get(v, a); }
template <> struct From<std::string> {
	static std::string get(const Value &v, Args &) { return v.asString(); }
};
template <> struct From<std::string_view> {
	static std::string get(const Value &v, Args &) { return v.asString(); }
};
template <> struct From<std::filesystem::path> {
	static std::filesystem::path get(const Value &v, Args &) { return std::filesystem::path(v.asString()); }
};
const std::vector<Value> &elementsOf(const Value &v, Args &a);
template <class T, class A> struct From<std::vector<T, A>> {
	static std::vector<T, A> get(const Value &v, Args &a) {
		std::vector<T, A> out;
		for (const auto &e : elementsOf(v, a))
			out.push_back(fromV<T>(e, a));
		return out;
	}
};
template <> struct From<Shape> {
	static Shape get(const Value &v, Args &a) {
		std::vector<Index> d = fromV<std::vector<Index>>(v, a);
		if (d.size() > Shape::MaxRank)
			throw ValueError("OpenNN: a shape has at most " + std::to_string(Shape::MaxRank) + " dimensions", a.line, a.col);
		return Shape(d.begin(), d.end());
	}
};
template <class S, int R, int C, int O, int MR, int MC> struct From<Eigen::Matrix<S, R, C, O, MR, MC>> {
	static Eigen::Matrix<S, R, C, O, MR, MC> get(const Value &v, Args &a) {
		const auto &rows = elementsOf(v, a);
		Eigen::Matrix<S, R, C, O, MR, MC> m;
		if (C == 1 || R == 1) {
			m.resize((Eigen::Index)rows.size(), 1);
			if (R == 1)
				m.resize(1, (Eigen::Index)rows.size());
			for (size_t i = 0; i < rows.size(); i++)
				m((Eigen::Index)i) = fromV<S>(rows[i], a);
			return m;
		}
		size_t cols = rows.empty() ? 0 : elementsOf(rows[0], a).size();
		m.resize((Eigen::Index)rows.size(), (Eigen::Index)cols);
		for (size_t i = 0; i < rows.size(); i++) {
			const auto &r = elementsOf(rows[i], a);
			if (r.size() != cols)
				throw ValueError("OpenNN: every row of a matrix must have " + std::to_string(cols) + " values; row " + std::to_string(i) + " has " + std::to_string(r.size()), a.line, a.col);
			for (size_t j = 0; j < cols; j++)
				m((Eigen::Index)i, (Eigen::Index)j) = fromV<S>(r[j], a);
		}
		return m;
	}
};
template <class S, int N, int O, class I> struct From<Eigen::Tensor<S, N, O, I>> {
	static Eigen::Tensor<S, N, O, I> get(const Value &v, Args &a) {
		std::array<I, N> dims{};
		const Value *cur = &v;
		for (int d = 0; d < N; d++) { // dimensions from the first element of every level
			const auto &e = elementsOf(*cur, a);
			dims[d] = (I)e.size();
			if (d < N - 1) {
				if (e.empty())
					break;
				cur = &e[0];
			}
		}
		Eigen::Tensor<S, N, O, I> t(dims);
		std::array<I, N> idx{};
		std::function<void(const Value &, int)> fill = [&](const Value &x, int d) {
			const auto &e = elementsOf(x, a);
			if ((I)e.size() != dims[d])
				throw ValueError("OpenNN: the nested lists of a tensor must all have the same length at one depth", a.line, a.col);
			for (I i = 0; i < dims[d]; i++) {
				idx[d] = i;
				if (d == N - 1)
					t(idx) = fromV<S>(e[(size_t)i], a);
				else
					fill(e[(size_t)i], d + 1);
			}
		};
		fill(v, 0);
		return t;
	}
};
template <class A, class B> struct From<std::pair<A, B>> {
	static std::pair<A, B> get(const Value &v, Args &a) {
		const auto &e = elementsOf(v, a);
		if (e.size() != 2)
			throw ValueError("OpenNN: a pair is a list of 2 values", a.line, a.col);
		return {fromV<A>(e[0], a), fromV<B>(e[1], a)};
	}
};
} // namespace yopennn
namespace yopennn {
template <class R, class P> const void *rawRoot(P *p) { return static_cast<const R *>(p); }
template <class R, class P> const void *rawRoot(const std::unique_ptr<P> &p) { return static_cast<const R *>(p.get()); }
}
#include "gen.hpp" // the generated definitions
namespace yopennn {
// a y-- function where OpenNN takes a std::function: OpenNN calls it on the program's thread (checked for every
// such parameter in OpenNN 8.0.1), so the call goes straight to the VM. An error in it comes out of the OpenNN call.
ymmlib::Caller &caller();
void setCaller(const ymmlib::Caller &c);
template <class R, class... A> struct From<std::function<R(A...)>> {
	static std::function<R(A...)> get(const Value &v, Args &a) {
		int line = a.line, col = a.col;
		return [v, line, col](A... args) -> R {
			Args *none = nullptr;
			(void)none;
			std::vector<Value> in;
			std::vector<Value> dummy;
			Args ctxArgs{dummy, 0, line, col};
			Ctx cx{ctxArgs, nullptr, nullptr};
			(in.push_back(toV(cx, args)), ...);
			Value r = caller()(v, in, line, col);
			if constexpr (!std::is_void<R>::value)
				return fromV<R>(r, ctxArgs);
		};
	}
};
}
namespace yopennn {
// preconditions the binding adds where OpenNN does not check (see CHECKS in gen/generate.py)
void checkIndex(Args &a, size_t i, Index limit, const char *what);
void checkIndices(Args &a, size_t i, Index limit, const char *what);
void checkAtLeast(Args &a, size_t i, Index least);
void checkCount(Args &a, size_t i, Index count, const char *what);
void checkInputs(Args &a, size_t i, const Shape &input);
}
namespace yopennn {
// an argument OpenNN changed in place: the caller's list gets the new contents
template <class T> void writeBack(Args &a, size_t i, const T &value) {
	Value v = toV(Ctx{a, nullptr, nullptr}, value);
	if (a.v(i).type == ValueType::LIST && v.type == ValueType::LIST)
		static_cast<ListObject *>(a.v(i).ref.get())->elements = static_cast<ListObject *>(v.ref.get())->elements;
}
}
