"""minaudit — Minimum Sufficient Evidence for Auditable LLM Agents (MVP).

Making this a regular package (rather than an implicit PEP-420 namespace
package) gives ``minaudit.__file__`` a real value and makes ``import minaudit``
robust regardless of the current working directory or whether an editable
install is present. See ``DESIGN.md`` for the module contract.
"""

__version__ = "0.1.0"
