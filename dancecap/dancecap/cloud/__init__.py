"""Cloud backends behind one interface, with cost-aware routing (docs/CLOUD_ROUTING.md).

providers: runpod (remote.pod_session + the hm-farm network volume), colab (the owner's Google AI Pro compute units through
the official Colab CLI, or a runner notebook polling a Drive queue). router.plan / router.session pick the cheapest
feasible place to run a job by default; provider= / gpu= (or DANCECAP_CLOUD_PROVIDER) override it.
"""
from .base import CloudJob, Offer, ProviderUnavailable, load_config  # noqa: F401
