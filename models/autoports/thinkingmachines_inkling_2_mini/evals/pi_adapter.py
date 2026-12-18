# SPDX-License-Identifier: Apache-2.0

from harbor.agents.installed.pi import Pi


class InklingPi(Pi):
    """Attach Harbor's trial ID and select the server's chat wire format."""

    def _build_custom_models_json(self, access, model_id):
        config = super()._build_custom_models_json(access, model_id)
        provider = config["providers"]["harbor-endpoint"]
        provider["headers"] = {"X-Session-ID": self.session_id}
        provider["models"][0]["compat"] = {
            "maxTokensField": "max_tokens",
            "supportsDeveloperRole": False,
            "supportsStore": False,
            "supportsUsageInStreaming": True,
        }
        return config
