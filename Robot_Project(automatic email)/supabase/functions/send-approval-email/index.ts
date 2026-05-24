const RESEND_API_KEY = Deno.env.get("RESEND_API_KEY");
const PROJECT_URL = Deno.env.get("PROJECT_URL");
const SERVICE_ROLE_KEY = Deno.env.get("SERVICE_ROLE_KEY");

Deno.serve(async (req) => {
  try {
    const payload = await req.json();
    console.log("Payload received:", JSON.stringify(payload));

    const user = payload.record ?? payload.new ?? payload;
    const oldUser = payload.old_record ?? payload.old ?? null;

    console.log("User:", JSON.stringify(user));
    console.log("Old user:", JSON.stringify(oldUser));

    if (!RESEND_API_KEY || !PROJECT_URL || !SERVICE_ROLE_KEY) {
      throw new Error("Missing required environment variables");
    }

    if (!user) {
      throw new Error("No user data received");
    }

    const newStatus = user.approval_status;
    const oldStatus = oldUser?.approval_status;

    if (newStatus === oldStatus) {
      return new Response("No approval status change");
    }

    if (newStatus !== "approved" && newStatus !== "rejected") {
      return new Response("Status ignored");
    }

    if (user.approval_email_sent === true) {
      return new Response("Approval email already sent");
    }

    const language = user.preferred_language ?? "en";
    const isArabic = language === "ar";

    const subject =
      newStatus === "approved"
        ? isArabic
          ? "تمت الموافقة على التسجيل"
          : "Registration Approved"
        : isArabic
          ? "تم رفض التسجيل"
          : "Registration Rejected";

    const html =
      newStatus === "approved"
        ? isArabic
          ? `
            <div dir="rtl" style="font-family: Arial, sans-serif; text-align: right;">
              مرحباً ${user.full_name}،<br><br>
              تمت الموافقة على تسجيلك. يمكن للروبوت الآن التعرف عليك والتفاعل معك.
            </div>
          `
          : `
            <div style="font-family: Arial, sans-serif;">
              Hello ${user.full_name},<br><br>
              Your registration has been approved. The robot can now recognize and interact with you.
            </div>
          `
        : isArabic
          ? `
            <div dir="rtl" style="font-family: Arial, sans-serif; text-align: right;">
              مرحباً ${user.full_name}،<br><br>
              لم تتم الموافقة على تسجيلك. يرجى التواصل مع مسؤول المشروع لمزيد من المعلومات.
            </div>
          `
          : `
            <div style="font-family: Arial, sans-serif;">
              Hello ${user.full_name},<br><br>
              Your registration was not approved. Please contact the project admin for more information.
            </div>
          `;

    const emailResponse = await fetch("https://api.resend.com/emails", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${RESEND_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        from: "Robot Project <noreply@robosense.site>",
        to: [user.email],
        subject,
        html,
      }),
    });

    if (!emailResponse.ok) {
      const error = await emailResponse.text();
      throw new Error(`Resend error: ${error}`);
    }

    const updateResponse = await fetch(
      `${PROJECT_URL}/rest/v1/registered_users?id=eq.${user.id}`,
      {
        method: "PATCH",
        headers: {
          apikey: SERVICE_ROLE_KEY,
          Authorization: `Bearer ${SERVICE_ROLE_KEY}`,
          "Content-Type": "application/json",
          Prefer: "return=minimal",
        },
        body: JSON.stringify({
          approval_email_sent: true,
        }),
      }
    );

    if (!updateResponse.ok) {
      const error = await updateResponse.text();
      throw new Error(`Supabase update error: ${error}`);
    }

    return new Response("Email sent and status updated");
  } catch (err) {
    console.error("Function error:", err.message);

    return new Response(`Function error: ${err.message}`, {
      status: 500,
    });
  }
});