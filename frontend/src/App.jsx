import { useEffect, useState } from "react";
import Login from "./pages/Login";
import Register from "./pages/Register";
import Dashboard from "./pages/Dashboard";
import "./App.css";

function App() {
  const [authMode, setAuthMode] = useState("login");
  const [currentUser, setCurrentUser] = useState(() => {
    try {
      const savedUser = localStorage.getItem("skinAuthUser");
      return savedUser ? JSON.parse(savedUser) : null;
    } catch (error) {
      console.error("Unable to load saved user:", error);
      return null;
    }
  });

  useEffect(() => {
    if (currentUser) {
      localStorage.setItem("skinAuthUser", JSON.stringify(currentUser));
      return;
    }

    localStorage.removeItem("skinAuthUser");
  }, [currentUser]);

  const handleLogin = (user) => {
    setCurrentUser(user);
  };

  const handleRegister = (user) => {
    setCurrentUser(user);
  };

  const handleLogout = () => {
    setCurrentUser(null);
    setAuthMode("login");
  };

  if (!currentUser) {
    return (
      <div className="auth-page">
        <div className="auth-toggle">
          <button
            className={authMode === "login" ? "active" : ""}
            type="button"
            onClick={() => setAuthMode("login")}
          >
            Login
          </button>
          <button
            className={authMode === "register" ? "active" : ""}
            type="button"
            onClick={() => setAuthMode("register")}
          >
            Register
          </button>
        </div>

        {authMode === "login" ? (
          <Login
            onLogin={handleLogin}
            switchToRegister={() => setAuthMode("register")}
          />
        ) : (
          <Register
            onRegister={handleRegister}
            switchToLogin={() => setAuthMode("login")}
          />
        )}
      </div>
    );
  }

  return <Dashboard user={currentUser} onLogout={handleLogout} />;
}

export default App;