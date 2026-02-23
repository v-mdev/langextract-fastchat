"""Simple test script for the FastChat plugin."""

import unittest
from unittest.mock import MagicMock, patch
import sys
import os

# Add the current directory to sys.path to import the plugin
sys.path.append(os.path.abspath("."))

from langextract_fastchat.provider import FastChatLanguageModel

class TestFastChatPlugin(unittest.TestCase):
    @patch("openai.OpenAI")
    def test_initialization(self, mock_openai):
        # Mock the models.list() call
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.models.list.return_value.data = [MagicMock(id="test-model")]

        # Test initialization with default base_url
        model = FastChatLanguageModel("fastchat:test-model")
        self.assertEqual(model.model_id, "test-model")
        self.assertEqual(model.base_url, "http://localhost:8000/v1")

        # Test initialization with explicit base_url in model_id
        model2 = FastChatLanguageModel("fastchat:http://remote-host:8000/v1")
        self.assertEqual(model2.base_url, "http://remote-host:8000/v1")

    @patch("openai.OpenAI")
    def test_inference(self, mock_openai):
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.models.list.return_value.data = [MagicMock(id="test-model")]
        
        # Mock the chat.completions.create call
        mock_response = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Test response"

        model = FastChatLanguageModel("fastchat:test-model")
        results = list(model.infer(["Hello"]))
        
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0].output, "Test response")
        self.assertEqual(results[0][0].score, 1.0)

if __name__ == "__main__":
    unittest.main()
