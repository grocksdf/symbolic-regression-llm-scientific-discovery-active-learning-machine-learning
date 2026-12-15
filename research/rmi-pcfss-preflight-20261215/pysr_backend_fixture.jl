using SymbolicRegression
using SymbolicRegression: Dataset, Node, PopMember, Options
using Random
Random.seed!(105)
X = reshape(collect(range(-1.4,1.4;length=90)),1,:)
y = sin.(1.7 .* vec(X) .+ 0.4)
option = Options(;
    binary_operators=(+,*), unary_operators=(sin,), maxsize=20, maxdepth=6,
    constraints=[(sin => 9)],
    nested_constraints=[(sin => [sin => 0])],
    optimizer_iterations=60, optimizer_nrestarts=0,
)
x = Node(Float64;feature=1)
dataset = Dataset(X,y)
tree = sin(1.4*x+0.2)
member = PopMember(dataset,tree,option;deterministic=true)
start_loss = member.loss
result,calls = SymbolicRegression.optimize_constants(dataset,member,option)
@assert isfinite(result.loss) && result.loss < min(start_loss/1000,1e-7)
println((julia=VERSION, backend=Base.pkgversion(SymbolicRegression), initial=start_loss,
         final=result.loss, cost=calls, expression=result.tree))
