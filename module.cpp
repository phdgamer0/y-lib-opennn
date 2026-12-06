// OpenNN: neural networks (OpenNN 8.0.1). The bindings are generated from OpenNN's headers by gen/generate.py into
// src_gen/; this file only loads them.
#include "rt.hpp"

extern "C" void YlangLoadModule(std::shared_ptr<Env> env, const std::vector<std::string> &symbols) {
	ymmlib::Module m(env, symbols, "OpenNN", "Neural networks with OpenNN 8.0.1: datasets, networks built from layers, losses, optimizers, training, testing, model selection, response optimization and export of a trained model to C, Python or JavaScript. Names follow OpenNN's own API.");
	yopennn::setCaller(m.caller());
	yopennn::registerEnums(m);
	yopennn::createClasses(m);
#define FAMILY(f) yopennn::reg_##f(m);
#include "families.inc"
#undef FAMILY
	m.finish();
}
