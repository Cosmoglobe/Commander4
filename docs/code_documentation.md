# Code Documentation
General documentation rules:
1. The docstrings and comments should reflect state, not history. Explain what the code does, not how it has evolved: That belongs in commits and PRs.
2. Never explain self-explanatory code: Assume people understand programming. Documentation should instead explain non-trivial code, expand on the code, or summarize the code.
3. Focus on *why* not *how*. People are already reading the code, they see what the code says. The comments should explain why the code is doing what it is doing.
4. Keep it simple and concise, and make every comment count: Every line of a function adds to the visual overhead of reading it.

## Type hints
**TLDR; Type hints should be used for all function arguments and return types.**

Use your best judgement on the level of detail: Often an `NDArray` is enough, because the type is either irrelevant or obvious. Other times it is important to specify `NDArray[np.complexfloating]`.

**Type hint example**
```Python
from numpy.typing import NDArray

def project_to_plane(points: NDArray, normal: NDArray, offset: float = 0.0,
                     normalize_input: bool = True) -> tuple[NDArray, NDArray]:
```


## Docstrings
**TLDR; All functions and classes should have a 1-line summary. Add more if necessary.**

- Docstrings exist to tell a user what a function does, and how to use it.
- A good docstring allows people to use your function without reading your code.
- Everything within reason: If your user is wondering what happens in some obscure edge case it might be better that they inspect the code.

Commander4 docstring style (similar to the Google convention):
- Argument types as type hints instead of in the docstring.
- A one-line summary directly after the `"""` of the function, as a command ("Project the
  points"), not a description ("Projects the points").
- Optionally extended explanation (4 spaces un-indented compared to the summary).
- Optionally use `Args:` and `Returns:` to describe arguments and return types.
- Specify Numpy array dimensions as e.g. `(nsamp, nfreq)` when a specific array shape is expected.
- Write code, names and values in single backticks, as in Markdown: `max_iter`, `'remove'`. Do not use the double backticks of reStructuredText (` ``max_iter`` `): nothing in Commander4 builds documentation from them, and they make the text harder to read. The same holds for comments.

**Docstring example**
```Python
from numpy.typing import NDArray

def project_to_plane(points: NDArray, normal: NDArray, offset: float = 0.0,
                     normalize_input: bool = True) -> tuple[NDArray, NDArray]:
    """Project 3-D points onto a plane.

    The plane is defined by a normal vector and a scalar offset. Each point is moved along
    the normal until it lies on the plane. The signed distance travelled is returned
    alongside projected points, so the operation can be undone.

    Points already on the plane are returned unchanged, with a distance of exactly zero.

    Args:
        points: (n_points, 3) Cartesian coordinates to project.
        normal: (3,) Vector perpendicular to the plane. Need not be a unit vector unless
            normalize_input is False.
        offset: Signed distance from the origin to the plane, measured along the unit normal.
        normalize_input: If True, scale normal to unit length first. Set to False only when
            the caller has already done this, to avoid the redundant square root.

    Returns:
        A tuple of two arrays. The first is (n_points, 3), the projected points. The second
        is (n_points,), the signed distance each point moved, positive along the normal.
    """
```

## Comments
**TLDR; Use the minimum amount of comments that makes the code easy to follow.**

While docstrings are aimed at someone just looking to use a function, comments add details to someone who needs to understand every detail of a function (for example to modify it). 

Example good uses of comments:
+ Expanding on implementation decisions or pitfalls: "# Hard-coded to float64, or the accumulation can become inaccurate."
+ Guiding the reader through a long function: "# Start of the component separation calculations."
+ Helping the reader paint a picture: "# This becomes a list of tuples pairing ranks, i.e. [(1,3), (2,4), ...]"
+ Explaining non-trivial intention: "# Sorted to observed-order, because it will provide better memory locality for the mapmaker."

Examples of bad uses of comments:
- Repeating trivial code: "# Looping over the components"
- Unnecessarily verbose. For example, if your fancy 1-liner takes 2 lines of comments to explain, maybe just make it longer but easier to understand.