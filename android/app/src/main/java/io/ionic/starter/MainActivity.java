package io.ionic.starter;

import android.Manifest;
import android.content.pm.PackageManager;
import android.webkit.PermissionRequest;
import android.webkit.WebChromeClient;
import android.webkit.WebView;

import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {

    private static final int CAMERA_PERMISSION_REQUEST = 1001;

    private PermissionRequest pendingPermissionRequest;


    @Override
    public void onStart() {
        super.onStart();

        WebView webView = this.bridge.getWebView();

        webView.setWebChromeClient(
            new WebChromeClient() {

                @Override
                public void onPermissionRequest(
                    final PermissionRequest request
                ) {

                    runOnUiThread(() -> {

                        boolean requestsCamera = false;

                        for (String resource : request.getResources()) {

                            if (
                                PermissionRequest.RESOURCE_VIDEO_CAPTURE
                                    .equals(resource)
                            ) {
                                requestsCamera = true;
                                break;
                            }
                        }


                        if (!requestsCamera) {

                            request.deny();

                            return;
                        }


                        if (
                            ContextCompat.checkSelfPermission(
                                MainActivity.this,
                                Manifest.permission.CAMERA
                            )
                            == PackageManager.PERMISSION_GRANTED
                        ) {

                            request.grant(
                                new String[] {
                                    PermissionRequest
                                        .RESOURCE_VIDEO_CAPTURE
                                }
                            );

                        } else {

                            pendingPermissionRequest = request;

                            ActivityCompat.requestPermissions(
                                MainActivity.this,
                                new String[] {
                                    Manifest.permission.CAMERA
                                },
                                CAMERA_PERMISSION_REQUEST
                            );
                        }

                    });
                }
            }
        );
    }


    @Override
    public void onRequestPermissionsResult(
        int requestCode,
        String[] permissions,
        int[] grantResults
    ) {

        super.onRequestPermissionsResult(
            requestCode,
            permissions,
            grantResults
        );


        if (
            requestCode
                == CAMERA_PERMISSION_REQUEST
        ) {

            if (
                pendingPermissionRequest != null
            ) {

                if (
                    grantResults.length > 0
                    &&
                    grantResults[0]
                        == PackageManager.PERMISSION_GRANTED
                ) {

                    pendingPermissionRequest.grant(
                        new String[] {
                            PermissionRequest
                                .RESOURCE_VIDEO_CAPTURE
                        }
                    );

                } else {

                    pendingPermissionRequest.deny();
                }

                pendingPermissionRequest = null;
            }
        }
    }
}