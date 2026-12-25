import uuid
import argparse
import ast
import math
from func_timeout import func_timeout
from geotenet.tools.utils.utils import *
from geotenet.tools.utils.server_utils import *
from geotenet.tools.online_workers.base_tool_worker import BaseToolWorker

worker_id = str(uuid.uuid4())[:6]
logger = build_logger(__file__, f"Calculator_Worker_{worker_id}.log")

# ------------------------
# Safe eval for calculator
# ------------------------
# One Python expression, checked before Python evaluates it: only the names below, no assignments, no attribute
# starting with "_" (the way out of an eval sandbox), no "__" names, and "^" means power. Python does the arithmetic.
MATH_NAMES = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
BUILTIN_NAMES = {f.__name__: f for f in (abs, all, any, bool, dict, divmod, enumerate, float, int, len, list, max, min,
                                         range, reversed, round, set, sorted, str, sum, tuple, zip)}
NAMESPACE = {**BUILTIN_NAMES, **MATH_NAMES, "math": math}  # math wins for shared names: pow is math.pow
# Attributes allowed on values other than the math module (seen in Calculator calls: dict.get, list.count, ...).
VALUE_ATTRIBUTES = {"get", "keys", "values", "items", "count", "index", "as_integer_ratio", "is_integer", "real",
                    "imag", "conjugate", "bit_length", "lower", "upper", "strip", "split", "join", "startswith",
                    "endswith", "union", "intersection", "difference"}
ALLOWED_NODES = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Store, ast.BinOp, ast.UnaryOp, ast.BoolOp,
                 ast.Compare, ast.IfExp, ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple,
                 ast.List, ast.Set, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
                 ast.comprehension, ast.Lambda, ast.arguments, ast.arg, ast.Starred, ast.JoinedStr,
                 ast.FormattedValue, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
MAX_INT_POWER_BITS = 100_000  # an integer power larger than this is refused instead of hanging the worker

CALCULATOR_ERROR_GUIDANCE = (
    "Calculator evaluates one Python math expression with the numbers written in it: arithmetic (** or ^ for powers), "
    "comparisons, the math functions (sqrt, log, floor, ...) and " + ", ".join(sorted(BUILTIN_NAMES)) + "."
)


class CalculatorError(ValueError):
    pass


def guarded_pow(base, exponent):
    if (isinstance(base, int) and isinstance(exponent, int) and abs(base) > 1 and exponent > 0
            and exponent * math.log2(abs(base)) > MAX_INT_POWER_BITS):
        raise CalculatorError(f"the power {base} ** {exponent} is too large")
    return base ** exponent


class _PowerCalls(ast.NodeTransformer):
    """a ** b and a ^ b both become guarded_pow(a, b): every '^' written in a Calculator call meant a power."""

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, (ast.Pow, ast.BitXor)):
            return ast.copy_location(
                ast.Call(func=ast.Name(id="__pow", ctx=ast.Load()), args=[node.left, node.right], keywords=[]), node)
        return node


def _check(tree):
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            name = "':=' (assignment)" if isinstance(node, ast.NamedExpr) else f"'{type(node).__name__}'"
            raise CalculatorError(f"{name} is not allowed in a Calculator expression")
        if isinstance(node, ast.Name) and node.id.startswith("__"):  # "_" stays usable as a loop variable
            raise CalculatorError(f"the name '{node.id}' is not allowed")
        if isinstance(node, ast.Attribute):
            on_math = isinstance(node.value, ast.Name) and node.value.id == "math"
            if node.attr.startswith("_") or not (on_math or node.attr in VALUE_ATTRIBUTES):
                raise CalculatorError(f"the attribute '.{node.attr}' is not allowed")


def safe_eval(expr):
    source = str(expr).strip()
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as error:
        try:
            ast.parse(source, mode="exec")
        except SyntaxError:
            message = error.msg if error.msg.startswith("invalid syntax") else f"invalid syntax: {error.msg}"
            raise CalculatorError(message) from None
        raise CalculatorError("the Calculator evaluates one expression, not assignments or several statements; "
                              "write the values into a single expression") from None
    _check(tree)
    code = compile(ast.fix_missing_locations(_PowerCalls().visit(tree)), "<expression>", "eval")
    namespace = {**NAMESPACE, "__pow": guarded_pow, "__builtins__": {}}
    try:
        return eval(code, namespace)
    except NameError as error:
        raise CalculatorError(f"unknown name '{error.name}': write the numbers into the expression") from None


class CalculatorToolWorker(BaseToolWorker):
    def __init__(self,
                 controller_addr,
                 worker_addr="auto",
                 worker_id=worker_id,
                 no_register=False,
                 model_name="Calculator",
                 model_path="",
                 model_base="",
                 load_8bit=False,
                 load_4bit=False,
                 device="",
                 limit_model_concurrency=1,
                 host="0.0.0.0",
                 port=None,
                 model_semaphore=None,
                 timeout=2):
        self.timeout = timeout
        super().__init__(
            controller_addr,
            worker_addr,
            worker_id,
            no_register,
            model_path,
            model_base,
            model_name,
            load_8bit,
            load_4bit,
            device,
            limit_model_concurrency,
            host,
            port,
            model_semaphore
        )

    def init_model(self):
        logger.info(f"Calculator tool initialized with timeout={self.timeout}s")

    def generate(self, params):
        if "expression" not in params:
            txt_e = (
                "Missing required parameter: 'expression' for calculator. "
                f"{CALCULATOR_ERROR_GUIDANCE}"
            )
            logger.error(txt_e)
            return {"text": txt_e, "error_code": 2}

        expression = params.get("expression")

        try:
            result = func_timeout(self.timeout, safe_eval, [expression])
            return {"text": f"{result}", "error_code": 0}
        except Exception as e:
            txt_e = f"Error in calculator: {e}. {CALCULATOR_ERROR_GUIDANCE}"
            logger.error(txt_e)
            return {"text": txt_e, "error_code": 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20010)  # different default than OCR
    parser.add_argument("--worker-address", type=str, default="auto")
    parser.add_argument("--controller-address", type=str, default="http://0.0.0.0:20001")
    parser.add_argument("--limit-model-concurrency", type=int, default=5)
    parser.add_argument("--stream-interval", type=int, default=1)
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()
    logger.info(f"args: {args}")

    worker = CalculatorToolWorker(
        controller_addr=args.controller_address,
        worker_addr=args.worker_address,
        worker_id=worker_id,
        limit_model_concurrency=args.limit_model_concurrency,
        host=args.host,
        port=args.port,
        no_register=args.no_register
    )
    worker.run()
