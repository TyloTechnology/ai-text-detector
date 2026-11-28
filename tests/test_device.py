"""Device-selection and tensor-placement checks; no model downloads or weight loads."""
import os
from unittest import TestCase, mock, skipUnless

os.environ.setdefault('OWENIZER_DETECTOR_DEVICE', 'cpu')
import torch
from owenizer_detector import models


class DeviceTests(TestCase):
    def test_cpu_default_never_initializes_cuda(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(torch.cuda, 'is_available') as available:
            self.assertEqual(str(models.classifier_device()), 'cpu')
            available.assert_not_called()

    def test_invalid_or_automatic_device_is_rejected(self):
        for value in ('auto', 'mps', 'cuda:x', 'cuda:-1', 'cuda:1:2', ''):
            with self.subTest(value=value), self.assertRaises(ValueError):
                models.classifier_device(value)

    def test_cuda_request_fails_when_unavailable(self):
        with mock.patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                models.classifier_device('cuda')

    def test_cuda_index_is_validated(self):
        with mock.patch.object(torch.cuda, 'is_available', return_value=True), mock.patch.object(torch.cuda, 'device_count', return_value=1):
            self.assertEqual(str(models.classifier_device('cuda:0')), 'cuda:0')
            with self.assertRaisesRegex(RuntimeError, 'index'):
                models.classifier_device('cuda:1')

    def test_both_input_tensors_reach_the_selected_model_device(self):
        wrapper = models.Classifier.__new__(models.Classifier)
        wrapper.device = torch.device('cpu')
        wrapper.kind = 'single_logit'
        def forward(**kwargs):
            self.assertEqual(kwargs['input_ids'].device, wrapper.device)
            self.assertEqual(kwargs['attention_mask'].device, wrapper.device)
            return type('Output', (), {'logits': torch.tensor([[1.25]])})()
        wrapper.model = mock.Mock(side_effect=forward)
        self.assertEqual(wrapper._forward(torch.tensor([[1, 2]]), torch.tensor([[1, 1]])), [1.25])

    @skipUnless(torch.cuda.is_available(), 'Requires the target NVIDIA/CUDA runtime')
    def test_real_cuda_tensor_transfer(self):
        wrapper = models.Classifier.__new__(models.Classifier)
        wrapper.device = torch.device('cuda:0')
        wrapper.kind = 'single_logit'
        def forward(**kwargs):
            self.assertEqual(kwargs['input_ids'].device, wrapper.device)
            self.assertEqual(kwargs['attention_mask'].device, wrapper.device)
            return type('Output', (), {'logits': torch.tensor([[1.25]], device=wrapper.device)})()
        wrapper.model = mock.Mock(side_effect=forward)
        self.assertEqual(wrapper._forward(torch.tensor([[1, 2]]), torch.tensor([[1, 1]])), [1.25])

    @mock.patch.object(models, 'DEVICE', torch.device('cuda:0'))
    def test_unused_binoculars_cannot_silently_run_on_cpu_in_cuda_mode(self):
        with self.assertRaisesRegex(RuntimeError, 'Binoculars'):
            models.Binoculars()
